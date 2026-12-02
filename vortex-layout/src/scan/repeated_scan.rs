// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp;
use std::future::Future;
use std::iter;
use std::ops::Range;
use std::sync::Arc;

use futures::Stream;
use futures::StreamExt;
use futures::future;
use futures::future::BoxFuture;
use futures::stream;
use futures::stream::BoxStream;
use itertools::Either;
use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_array::iter::ArrayIterator;
use vortex_array::iter::ArrayIteratorAdapter;
use vortex_array::stream::ArrayStream;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::Handle;
use vortex_io::session::RuntimeSessionExt;
use vortex_scan::selection::Selection;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutReaderRef;
use crate::scan::filter::FilterExpr;
use crate::scan::splits::Splits;
use crate::scan::tasks::TaskContext;
use crate::scan::tasks::split_exec;

/// A projected subset (by indices, range, and filter) of rows from a Vortex data source.
///
/// The method of this struct enable, possibly concurrent, scanning of multiple row ranges of this
/// data source.
pub struct RepeatedScan<A: 'static + Send> {
    session: VortexSession,
    layout_reader: LayoutReaderRef,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    ordered: bool,
    /// Optionally read a subset of the rows in the file.
    row_range: Option<Range<u64>>,
    /// The selection mask to apply to the selected row range.
    selection: Selection,
    /// The natural splits of the file.
    splits: Splits,
    /// The number of splits to make progress on concurrently **per-thread**.
    concurrency: usize,
    /// The most splits whose map function runs ahead of the consumer, if capped.
    max_decoded_splits: Option<usize>,
    /// Function to apply to each [`ArrayRef`] within the spawned split tasks.
    map_fn: Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>,
    /// Maximal number of rows to read (after filtering)
    limit: Option<u64>,
    /// The dtype of the projected arrays.
    dtype: DType,
}

impl RepeatedScan<ArrayRef> {
    pub fn dtype(&self) -> &DType {
        &self.dtype
    }

    pub fn execute_array_iter<B: BlockingRuntime>(
        &self,
        row_range: Option<Range<u64>>,
        runtime: &B,
    ) -> VortexResult<impl ArrayIterator + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream(row_range)?;
        let iter = runtime.block_on_stream(stream);
        Ok(ArrayIteratorAdapter::new(dtype, iter))
    }

    pub fn execute_array_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<impl ArrayStream + Send + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream(row_range)?;
        Ok(ArrayStreamAdapter::new(dtype, stream))
    }
}

impl<A: 'static + Send> RepeatedScan<A> {
    /// Constructor just to allow `scan_builder` to create a `RepeatedScan`.
    #[expect(
        clippy::too_many_arguments,
        reason = "all arguments are needed for scan construction"
    )]
    pub fn new(
        session: VortexSession,
        layout_reader: LayoutReaderRef,
        projection: BoundExpression,
        filter: Option<BoundExpression>,
        ordered: bool,
        row_range: Option<Range<u64>>,
        selection: Selection,
        splits: Splits,
        concurrency: usize,
        map_fn: Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>,
        limit: Option<u64>,
        dtype: DType,
    ) -> Self {
        Self {
            session,
            layout_reader,
            projection,
            filter,
            ordered,
            row_range,
            selection,
            splits,
            concurrency,
            max_decoded_splits: None,
            map_fn,
            limit,
            dtype,
        }
    }

    /// Caps the splits whose map function runs ahead of the consumer.
    ///
    /// See [`ScanBuilder::with_max_decoded_splits`](crate::scan::scan_builder::ScanBuilder::with_max_decoded_splits).
    pub fn with_max_decoded_splits(mut self, max_decoded_splits: Option<usize>) -> Self {
        assert!(max_decoded_splits.is_none_or(|max| max > 0));
        self.max_decoded_splits = max_decoded_splits;
        self
    }

    pub fn execute(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<Vec<BoxFuture<'static, VortexResult<Option<A>>>>> {
        self.split_tasks(row_range, Arc::clone(&self.map_fn))
    }

    /// Builds one task per split. Each task reads, filters and projects its split, then
    /// applies `mapper`.
    fn split_tasks<B: 'static + Send>(
        &self,
        row_range: Option<Range<u64>>,
        mapper: MapFn<B>,
    ) -> VortexResult<Vec<BoxFuture<'static, VortexResult<Option<B>>>>> {
        let selection_range: Option<Range<u64>> = match &self.selection {
            Selection::IncludeByIndex(buf) if !buf.is_empty() => {
                Some(buf[0]..buf[buf.len() - 1] + 1)
            }
            Selection::IncludeRoaring(roaring) if !roaring.is_empty() => {
                Some(roaring.min().vortex_expect("empty")..roaring.max().vortex_expect("empty") + 1)
            }
            _ => None,
        };
        let row_range = intersect_ranges(self.row_range.as_ref(), row_range);
        let row_range = intersect_ranges(row_range.as_ref(), selection_range);

        let ranges = match &self.splits {
            Splits::Natural(vec) => {
                debug_assert!(vec.is_sorted());
                let splits_iter = match row_range {
                    None => Either::Left(vec.iter().copied()),
                    Some(range) => {
                        if range.is_empty() {
                            return Ok(Vec::new());
                        }
                        let lo = vec.partition_point(|&x| x <= range.start);
                        let hi = vec.partition_point(|&x| x < range.end);
                        Either::Right(
                            iter::once(range.start)
                                .chain(vec[lo..hi].iter().copied())
                                .chain(iter::once(range.end)),
                        )
                    }
                };

                Either::Left(splits_iter.tuple_windows().map(|(start, end)| start..end))
            }
            Splits::Ranges(ranges) => Either::Right(match row_range {
                None => Either::Left(ranges.iter().cloned()),
                Some(range) => {
                    if range.is_empty() {
                        return Ok(Vec::new());
                    }
                    Either::Right(ranges.iter().filter_map(move |r| {
                        let start = cmp::max(r.start, range.start);
                        let end = cmp::min(r.end, range.end);
                        (start < end).then_some(start..end)
                    }))
                }
            }),
        };

        let mut limit = self.limit;
        let mut tasks = Vec::new();
        let ctx = Arc::new(TaskContext {
            filter: self.filter.clone().map(|f| Arc::new(FilterExpr::new(f))),
            reader: Arc::clone(&self.layout_reader),
            projection: self.projection.clone(),
            mapper,
        });

        for range in ranges {
            let row_mask = self.selection.row_mask(&range);
            if row_mask.mask().all_false() {
                continue;
            }

            tasks.push(split_exec(Arc::clone(&ctx), row_mask, limit.as_mut())?);
            if limit.is_some_and(|l| l == 0) {
                break;
            }
        }

        Ok(tasks)
    }

    pub fn execute_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<impl Stream<Item = VortexResult<A>> + Send + 'static + use<A>> {
        Ok(self
            .prepare_tasks(row_range)?
            .into_stream(self.session.handle()))
    }

    /// Builds the scan's split tasks, ready to stream with [`SplitTasks::into_stream`].
    pub(crate) fn prepare_tasks(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<SplitTasks<A>> {
        let concurrency = self.concurrency * get_available_parallelism().unwrap_or(1);
        let tasks = match self.max_decoded_splits {
            Some(max_decoded_splits) if max_decoded_splits < concurrency => {
                SplitTaskKind::Deferred {
                    tasks: self.split_tasks(row_range, Arc::new(Ok))?,
                    map_fn: Arc::clone(&self.map_fn),
                    max_decoded_splits,
                }
            }
            _ => SplitTaskKind::Mapped(self.split_tasks(row_range, Arc::clone(&self.map_fn))?),
        };
        Ok(SplitTasks {
            tasks,
            ordered: self.ordered,
            concurrency,
        })
    }
}

/// A function applied to each projected split array.
type MapFn<A> = Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>;

/// The split tasks of a prepared scan.
pub(crate) struct SplitTasks<A> {
    tasks: SplitTaskKind<A>,
    ordered: bool,
    /// The number of split tasks that run at once.
    concurrency: usize,
}

enum SplitTaskKind<A> {
    /// Each task maps its own split as soon as it is read.
    Mapped(Vec<BoxFuture<'static, VortexResult<Option<A>>>>),
    /// Tasks read splits ahead of the consumer, but `map_fn` runs on at most
    /// `max_decoded_splits` of them ahead of it.
    Deferred {
        tasks: Vec<BoxFuture<'static, VortexResult<Option<ArrayRef>>>>,
        map_fn: MapFn<A>,
        max_decoded_splits: usize,
    },
}

impl<A: 'static + Send> SplitTasks<A> {
    /// Spawns the tasks on `handle` as the stream pulls them, `concurrency` at a time.
    pub(crate) fn into_stream(self, handle: Handle) -> BoxStream<'static, VortexResult<A>> {
        let Self {
            tasks,
            ordered,
            concurrency,
        } = self;
        match tasks {
            SplitTaskKind::Mapped(tasks) => {
                let tasks = stream::iter(tasks).map(move |task| handle.spawn(task));
                buffer(tasks, ordered, concurrency)
                    .filter_map(|split| future::ready(split.transpose()))
                    .boxed()
            }
            SplitTaskKind::Deferred {
                tasks,
                map_fn,
                max_decoded_splits,
            } => {
                let spawner = handle.clone();
                let tasks = stream::iter(tasks).map(move |task| spawner.spawn(task));
                // A split's encoded arrays are much smaller than its mapped output, such as
                // Arrow batches, so reads keep their full concurrency.
                let mapped = buffer(tasks, ordered, concurrency)
                    .filter_map(|split| future::ready(split.transpose()))
                    .map(move |array| {
                        let map_fn = Arc::clone(&map_fn);
                        handle.spawn_cpu(move || map_fn(array?))
                    });
                buffer(mapped, ordered, max_decoded_splits).boxed()
            }
        }
    }
}

/// Run up to `concurrency` futures of `tasks` at once, in order when `ordered` is set.
fn buffer<T: 'static + Send>(
    tasks: impl Stream<Item = impl Future<Output = T> + Send + 'static> + Send + 'static,
    ordered: bool,
    concurrency: usize,
) -> BoxStream<'static, T> {
    if ordered {
        tasks.buffered(concurrency).boxed()
    } else {
        tasks.buffer_unordered(concurrency).boxed()
    }
}

fn intersect_ranges(left: Option<&Range<u64>>, right: Option<Range<u64>>) -> Option<Range<u64>> {
    match (left, right) {
        (None, None) => None,
        (None, Some(r)) => Some(r),
        (Some(l), None) => Some(l.clone()),
        (Some(l), Some(r)) => Some(cmp::max(l.start, r.start)..cmp::min(l.end, r.end)),
    }
}
