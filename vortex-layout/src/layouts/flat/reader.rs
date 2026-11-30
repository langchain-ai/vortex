// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::expr::BoundExpression;
use vortex_array::optimizer::kernels::ArrayKernels;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::fns::is_not_null::IsNotNull;
use vortex_array::scalar_fn::fns::is_null::IsNull;
use vortex_array::serde::SerializedArray;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::layouts::SharedArrayFuture;
use crate::layouts::flat::FlatLayout;
use crate::reader::LayoutReader;
use crate::reader::RowSplits;
use crate::reader::SplitRange;
use crate::segments::SegmentSource;

/// The threshold of mask density below which we will evaluate the expression only over the
/// selected rows, and above which we evaluate the expression over all rows and then select
/// after.
// TODO(ngates): more experimentation is needed, and this should probably be dynamic based on the
//  actual expression? Perhaps all expressions are given a selection mask to decide for themselves?
const EXPR_EVAL_THRESHOLD: f64 = 0.2;

/// Counts the slots of `predicate_array` that hold `flat_array` beneath a scalar function which
/// has to decode it.
///
/// [`ArrayRef::apply_bound`] places the same array under every reference the predicate makes to
/// its input, and the executor evaluates each of those scalar functions separately. A function
/// with an execute-parent kernel for the encoding works on the encoded values, and `IsNull` and
/// `IsNotNull` read only validity. Any other function decodes the whole array for itself, so `n`
/// such references decode it `n` times.
///
/// Reduce rules have already run when `apply_bound` returns, so a reference that a rule pushed
/// into the encoding no longer holds `flat_array` and is not counted.
fn count_decoding_references(
    predicate_array: &ArrayRef,
    flat_array: &ArrayRef,
    kernels: &ArrayKernels,
) -> usize {
    // A canonical array is already decoded, and scalar functions evaluate a constant array
    // without expanding it.
    if flat_array.is_canonical() || flat_array.is::<Constant>() {
        return 0;
    }

    let mut decoding_reference_count = 0;
    let mut unvisited_arrays = vec![predicate_array];
    while let Some(parent) = unvisited_arrays.pop() {
        for child in parent.slots().iter().flatten() {
            if !ArrayRef::ptr_eq(child, flat_array) {
                unvisited_arrays.push(child);
                continue;
            }
            let reads_only_validity =
                parent.is::<ExactScalarFn<IsNull>>() || parent.is::<ExactScalarFn<IsNotNull>>();
            if !reads_only_validity
                && !kernels.has_execute_parent(parent.encoding_id(), flat_array.encoding_id())
            {
                decoding_reference_count += 1;
            }
        }
    }
    decoding_reference_count
}

pub struct FlatReader {
    layout: FlatLayout,
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    session: VortexSession,
}

impl FlatReader {
    pub(crate) fn new(
        layout: FlatLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            layout,
            name,
            segment_source,
            session,
        }
    }

    /// Register the segment request and return a future that would resolve into the deserialised array.
    fn array_future(&self) -> SharedArrayFuture {
        let row_count =
            usize::try_from(self.layout.row_count()).vortex_expect("row count must fit in usize");

        // We create the segment_fut here to ensure we give the segment reader visibility into
        // how to prioritize this segment, even if the `array` future has already been initialized.
        // This is gross... see the function's TODO for a maybe better solution?
        let segment_fut = self.segment_source.request(self.layout.segment_id());

        let ctx = self.layout.array_ctx().clone();
        let session = self.session.clone();
        let dtype = self.layout.dtype().clone();
        let array_tree = self.layout.array_tree().cloned();
        async move {
            let segment = segment_fut.await?;
            let parts = if let Some(array_tree) = array_tree {
                // Use the pre-stored flatbuffer from layout metadata combined with segment buffers.
                SerializedArray::from_flatbuffer_and_segment(array_tree, segment)?
            } else {
                // Parse the flatbuffer from the segment itself.
                SerializedArray::try_from(segment)?
            };
            parts
                .decode(&dtype, row_count, &ctx, &session)
                .map_err(Arc::new)
        }
        .boxed()
        .shared()
    }
}

impl LayoutReader for FlatReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.layout.row_count())?;
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            // TODO(ngates): if the mask density is low enough, or if the mask is dense within a range
            //  (as often happens with zone map pruning), then we could slice/filter the array prior
            //  to evaluating the expression.
            let mut array = array.clone().await?;
            let mask = mask.await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            let mut ctx = session.create_execution_ctx();
            let mask_density = mask.density();
            let predicate_array = array.clone().apply_bound(&expr)?;

            let decoding_reference_count =
                count_decoding_references(&predicate_array, &array, &session.kernels());

            let array_mask = if decoding_reference_count > 1 {
                // Decode the array once here instead of once per reference. A sparse mask is
                // applied before decoding, so an encoding that can filter itself decodes only the
                // selected rows.
                if mask_density < EXPR_EVAL_THRESHOLD {
                    let selected_array = array
                        .filter(mask.clone())?
                        .execute::<Canonical>(&mut ctx)?
                        .into_array();
                    let array_mask = selected_array
                        .apply_bound(&expr)?
                        .null_as_false()
                        .execute(&mut ctx)?;

                    mask.intersect_by_rank(&array_mask)
                } else {
                    let decoded_array = array.execute::<Canonical>(&mut ctx)?.into_array();
                    let array_mask = decoded_array
                        .apply_bound(&expr)?
                        .null_as_false()
                        .execute(&mut ctx)?;

                    mask.bitand(&array_mask)
                }
            } else if mask_density < EXPR_EVAL_THRESHOLD {
                // We have the choice to apply the filter or the expression first, we apply the
                // expression first so that it can try pushing down itself and then the filter
                // after this.
                let array = predicate_array.filter(mask.clone())?;
                let array_mask = array.null_as_false().execute(&mut ctx)?;

                mask.intersect_by_rank(&array_mask)
            } else {
                // Run over the full array, with a simpler bitand at the end.
                let array_mask = predicate_array.null_as_false().execute(&mut ctx)?;

                mask.bitand(&array_mask)
            };

            trace!(
                "Flat mask evaluation {} - {} (mask = {}) => {}",
                name,
                expr,
                mask_density,
                array_mask.density(),
            );

            Ok(array_mask)
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();

        Ok(async move {
            trace!("Flat array evaluation {} - {}", name, expr);

            let mut array = array.clone().await?;
            let mask = mask.await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            // First apply the filter to the array.
            // NOTE(ngates): we *must* filter first before applying the expression, as the
            // expression may depend on the filtered rows being removed e.g.
            //  `CAST(a, u8) WHERE a < 256`
            if !mask.all_true() {
                array = array.filter(mask)?;
            }

            // Evaluate the projection expression.
            array = array.apply_bound(&expr)?;

            Ok(array)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod test {
    use std::ops::Range;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::expr::Expression;
    use vortex_array::expr::eq;
    use vortex_array::expr::gt;
    use vortex_array::expr::is_not_null;
    use vortex_array::expr::is_null;
    use vortex_array::expr::like;
    use vortex_array::expr::lit;
    use vortex_array::expr::or;
    use vortex_array::expr::root;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_fsst::fsst_compress;
    use vortex_fsst::fsst_train_compressor;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_zstd::Zstd;

    use super::count_decoding_references;
    use crate::LayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    #[test]
    fn flat_identity() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;

            assert_eq!(
                format!("{}", layout),
                "vortex.flat(i32?, rows=5, segments=[0])"
            );

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into()?),
                )?
                .await?;

            assert_arrays_eq!(result, array, &mut ctx);

            Ok(())
        })
    }

    #[test]
    fn flat_expr() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();

            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = gt(root(), lit(3i32)).bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = BoolArray::from_iter([false, false, false, true, true].map(Some));
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[test]
    fn flat_unaligned_row_mask() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(&(2..4), &expr, MaskFuture::new_true(2))
                .unwrap()
                .await
                .unwrap();

            let expected = PrimitiveArray::new(buffer![3i32, 4], Validity::AllValid).into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    const PATH_COUNT: usize = 64;

    /// The encoding of the string array that a test stores in its flat layout.
    #[derive(Clone, Copy, Debug)]
    enum StringEncoding {
        VarBinView,
        Zstd,
        Fsst,
        Constant,
    }

    fn string_session() -> VortexSession {
        let session = new_session();
        vortex_fsst::initialize(&session);
        vortex_zstd::initialize(&session);
        session
    }

    /// Paths under four roots: a null every seventh row, a bare root every third row, and a
    /// child of the root otherwise.
    fn paths() -> Vec<Option<String>> {
        (0..PATH_COUNT)
            .map(|row| match (row % 7, row % 3) {
                (3, _) => None,
                (_, 0) => Some(format!("root-{}", row % 4)),
                _ => Some(format!("root-{}.child-{row}", row % 4)),
            })
            .collect()
    }

    fn encode_paths(encoding: StringEncoding, session: &VortexSession) -> VortexResult<ArrayRef> {
        let mut ctx = session.create_execution_ctx();
        let paths = VarBinViewArray::from_iter(paths(), DType::Utf8(Nullability::Nullable));
        Ok(match encoding {
            StringEncoding::VarBinView => paths.into_array(),
            StringEncoding::Zstd => Zstd::from_var_bin_view(&paths, 3, 0, &mut ctx)?.into_array(),
            StringEncoding::Fsst => {
                let paths = paths.into_array();
                let compressor = fsst_train_compressor(&paths, &mut ctx)?;
                fsst_compress(&paths, &compressor, &mut ctx)?.into_array()
            }
            StringEncoding::Constant => ConstantArray::new("root-1", PATH_COUNT).into_array(),
        })
    }

    /// Selects the rows of one subtree the way a caller that also keeps null paths would.
    fn null_or_subtree_predicate() -> Expression {
        or(
            is_null(root()),
            or(eq(root(), lit("root-1")), like(root(), lit("root-1.%"))),
        )
    }

    fn is_null_or_in_subtree(path: Option<&str>) -> bool {
        path.is_none_or(|path| path == "root-1" || path.starts_with("root-1."))
    }

    #[rstest]
    #[case::zstd_comparison_and_like(StringEncoding::Zstd, null_or_subtree_predicate(), 2)]
    #[case::zstd_single_comparison(StringEncoding::Zstd, eq(root(), lit("root-1")), 1)]
    #[case::zstd_validity_only(StringEncoding::Zstd, or(is_null(root()), is_not_null(root())), 0)]
    #[case::fsst_comparison_and_like(StringEncoding::Fsst, null_or_subtree_predicate(), 0)]
    #[case::constant_comparison_and_like(StringEncoding::Constant, null_or_subtree_predicate(), 0)]
    #[case::var_bin_view_comparison_and_like(
        StringEncoding::VarBinView,
        null_or_subtree_predicate(),
        0
    )]
    fn flat_filter_counts_decoding_references(
        #[case] encoding: StringEncoding,
        #[case] predicate: Expression,
        #[case] expected_decoding_reference_count: usize,
    ) -> VortexResult<()> {
        let session = string_session();
        let flat_array = encode_paths(encoding, &session)?;
        let predicate_array = flat_array
            .clone()
            .apply_bound(&predicate.bind(flat_array.dtype())?)?;

        assert_eq!(
            count_decoding_references(&predicate_array, &flat_array, &session.kernels()),
            expected_decoding_reference_count
        );
        Ok(())
    }

    #[rstest]
    fn flat_filter_matches_decoded_strings(
        #[values(StringEncoding::VarBinView, StringEncoding::Zstd, StringEncoding::Fsst)]
        encoding: StringEncoding,
        #[values(0..PATH_COUNT, 5..50)] row_range: Range<usize>,
        // Every row is above `EXPR_EVAL_THRESHOLD` and every eighth row is below it. A stride of
        // `PATH_COUNT` selects row 0 alone, which the shorter row range leaves out.
        #[values(1, 8, PATH_COUNT)] selected_row_stride: usize,
    ) -> VortexResult<()> {
        block_on(|handle| async move {
            let session = string_session().with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    encode_paths(encoding, &session)?
                        .to_array_stream()
                        .sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let predicate = null_or_subtree_predicate().bind(reader.dtype())?;
            let selected_rows =
                Mask::from_iter(row_range.clone().map(|row| row % selected_row_stride == 0));

            let matching_rows = reader
                .filter_evaluation(
                    &(row_range.start as u64..row_range.end as u64),
                    &predicate,
                    MaskFuture::ready(selected_rows.clone()),
                )?
                .await?;

            let paths = paths();
            let expected_matching_rows = Mask::from_iter(row_range.map(|row| {
                row % selected_row_stride == 0 && is_null_or_in_subtree(paths[row].as_deref())
            }));
            assert_eq!(matching_rows, expected_matching_rows);
            Ok(())
        })
    }
}
