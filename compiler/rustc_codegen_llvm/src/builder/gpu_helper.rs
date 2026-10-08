use rustc_abi::{Align, HasDataLayout, Size};
use rustc_codegen_ssa::MemFlags;
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, ReturnSlot,
};
use rustc_middle::ty::offload_meta::{OffloadMetadata, OffloadSize};
use rustc_span::bug;

use crate::builder::Builder;
use crate::builder::gpu_offload::OffloadGlobals;
use crate::context::SimpleCx;
use crate::intrinsic::TransferType;
use crate::llvm::{self, FunctionSignature, Type, TypeKind, Value};

pub(crate) fn scalar_width<'ll>(cx: &SimpleCx<'ll>, ty: Type<'ll>) -> u64 {
    if let Some(float) = cx.float_type(ty) {
        float.size().bits()
    } else if let Some(width) = cx.int_width(ty) {
        width
    } else if cx.type_kind(ty) == TypeKind::Pointer {
        bug!("scalar_width doesn't support pointer type {ty:?}")
    } else {
        bug!("scalar_width was called on a non scalar type {ty:?}")
    }
}

fn get_runtime_size<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    args: &[Value<'ll>],
    index: usize,
    meta: &OffloadMetadata,
) -> Value<'ll> {
    match meta.payload_size {
        OffloadSize::Slice { element_size } => {
            let length_idx = index + 1;
            let length = args[length_idx];
            let length_i64 = builder.intcast(length, builder.cx.type_i64(), false);
            builder.mul(length_i64, builder.cx.get_const_i64(element_size))
        }
        _ => bug!("unexpected offload size {:?}", meta.payload_size),
    }
}

// For now we have a very simplistic indexing scheme into our
// offload_{baseptrs,ptrs,sizes}. We will probably improve this along with our gpu frontend pr.
pub(crate) fn get_geps<'ll, 'tcx>(
    _builder: &mut Builder<'_, 'll, 'tcx>,
    a1: Value<'ll>,
    a2: Value<'ll>,
    a4: Value<'ll>,
    _is_dynamic: bool,
) -> [Value<'ll>; 3] {
    [a1, a2, a4]
}

pub(crate) fn synchronize_async_info<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    offload_globals: &OffloadGlobals<'ll>,
) {
    let cx = builder.cx;
    let ptr_ty = cx.type_ptr();
    let null = cx.const_null(ptr_ty);

    let async_info = builder.load(ptr_ty, offload_globals.async_info_global, Align::EIGHT);

    let is_null = builder.icmp(rustc_codegen_ssa::common::IntPredicate::IntEQ, async_info, null);

    let sync_bb = Builder::append_block(cx, builder.llfn(), "offload.async.sync");
    let done_bb = Builder::append_block(cx, builder.llfn(), "offload.async.sync.done");

    builder.cond_br(is_null, done_bb, sync_bb);

    unsafe {
        llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), sync_bb);
    }

    builder.call(
        offload_globals.async_info_synchronize_ty,
        None,
        None,
        offload_globals.async_info_synchronize,
        ReturnSlot::Direct,
        &[async_info],
        None,
        None,
    );

    builder.br(done_bb);

    unsafe {
        llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), done_bb);
    }
}

pub(crate) fn generate_mapper_call<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    geps: [Value<'ll>; 3],
    offload_globals: &OffloadGlobals<'ll>,
    o_type: Value<'ll>,
    fn_to_call: Value<'ll>,
    fn_ty: FunctionSignature<'ll>,
    num_args: u64,
    s_ident_t: Value<'ll>,
    transfer: TransferType,
) {
    let cx = builder.cx;
    let nullptr = cx.const_null(cx.type_ptr());
    let i64_max = cx.get_const_i64(u64::MAX);
    let num_args = cx.get_const_i32(num_args);
    let mut args =
        vec![s_ident_t, i64_max, num_args, geps[0], geps[1], geps[2], o_type, nullptr, nullptr];
    if matches!(transfer, TransferType::NowaitBegin) {
        let i32_0 = cx.get_const_i32(0);
        args.append(&mut vec![i32_0, nullptr, i32_0, nullptr]);
    }
    if matches!(transfer, TransferType::End) {
        // Unmapping must not race with kernels still in flight on the async queue.
        synchronize_async_info(builder, offload_globals);
    }
    builder.call(fn_ty, None, None, fn_to_call, ReturnSlot::Direct, &args, None, None);
}

/// Allocates and fills the `.offload_baseptrs`, `.offload_ptrs` and (if any size is dynamic)
/// `.offload_sizes` arrays for one mapper or kernel call, and returns them in that order.
pub(crate) fn preper_datatransfers<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    args: &[Value<'ll>],
    offload_sizes: Value<'ll>,
    metadata: &[OffloadMetadata],
    has_dynamic: bool,
) -> (Value<'ll>, Value<'ll>, Value<'ll>) {
    let cx = builder.cx;
    let num_args = args.len() as u64;
    let bb = builder.llbb();

    // Step 0)
    unsafe {
        llvm::LLVMRustPositionBuilderPastAllocas(builder.llbuilder(), builder.llfn());
    }

    let pointer_array_size = cx.data_layout().pointer_size() * num_args;
    // Baseptr are just the input pointer to the kernel, stored in a local alloca
    let a1 = builder.direct_alloca(pointer_array_size, Align::EIGHT, ".offload_baseptrs");
    // Ptrs are the result of a gep into the baseptr, at least for our trivial types.
    let a2 = builder.direct_alloca(pointer_array_size, Align::EIGHT, ".offload_ptrs");
    // These represent the sizes in bytes, e.g. the entry for `&[f64; 16]` will be 8*16.
    let size_array_size = Size::from_bytes(8) * num_args;

    let a4 = if has_dynamic {
        let alloc = builder.direct_alloca(size_array_size, Align::EIGHT, ".offload_sizes");

        builder.memcpy(
            alloc,
            Align::EIGHT,
            offload_sizes,
            Align::EIGHT,
            cx.get_const_i64(8 * args.len() as u64),
            MemFlags::empty(),
            None,
        );

        alloc
    } else {
        offload_sizes
    };

    // Step 1)
    unsafe {
        llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), bb);
    }

    // Now we allocate once per function param, a copy to be passed to one of our maps.
    let mut vals = vec![];
    let mut geps = vec![];
    for &v in args {
        let ty = cx.val_ty(v);
        let ty_kind = cx.type_kind(ty);
        let (base_val, gep_base) = match ty_kind {
            TypeKind::Pointer => (v, v),
            TypeKind::Half | TypeKind::Float | TypeKind::Double | TypeKind::Integer => {
                // FIXME(Sa4dUs): check for `f128` support, latest NVIDIA cards support it
                let num_bits = scalar_width(cx, ty);

                let bb = builder.llbb();
                unsafe {
                    llvm::LLVMRustPositionBuilderPastAllocas(builder.llbuilder(), builder.llfn());
                }
                let addr = builder.direct_alloca(Size::from_bytes(8), Align::EIGHT, "addr");
                unsafe {
                    llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), bb);
                }

                let cast = builder.bitcast(v, cx.type_ix(num_bits));
                let value = builder.zext(cast, cx.type_i64());
                builder.store(value, addr, Align::EIGHT);
                (value, addr)
            }
            other => bug!("offload does not support {other:?}"),
        };

        vals.push(base_val);
        geps.push(gep_base);
    }

    for i in 0..num_args {
        let pointer_offset = cx.const_usize((cx.data_layout().pointer_size() * i).bytes());
        let gep1 = builder.inbounds_ptradd(a1, pointer_offset);
        builder.store(vals[i as usize], gep1, Align::EIGHT);
        let gep2 = builder.inbounds_ptradd(a2, pointer_offset);
        builder.store(geps[i as usize], gep2, Align::EIGHT);

        if !matches!(metadata[i as usize].payload_size, OffloadSize::Static(_)) {
            let gep3 = builder.inbounds_ptradd(a4, cx.const_usize(8 * i));
            let size_val = get_runtime_size(builder, args, i as usize, &metadata[i as usize]);
            builder.store(size_val, gep3, Align::EIGHT);
        }
    }
    (a1, a2, a4)
}
