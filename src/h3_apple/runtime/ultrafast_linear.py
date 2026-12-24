"""UltraFast draft projections. These round differently from Fast.

The text encoder multiplies FP16 values with FP32 accumulation. On the
transformer, requantize the already verified affine matrices once per
worker. Signed rowwise weights and activations never enter the model cache.
RMS normalization follows MLX 0.32. See metal/p085_MLX_LICENSE.txt.
"""

from functools import cache
import mlx.core as mx
from .affine_native import _silu_table
from .turbo_kernels import TurboOps, _kernel, _run, _eps, _check_rows, add_residual
from .turbo_x2 import _MPP_HEADER

TEXT_PROJECTION = r"""
using namespace mpp::tensor_ops;
constexpr auto desc=matmul2d_descriptor(64,128,static_cast<int>(dynamic_extent),false,true,false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc,execution_simdgroups<4>> op;
using T=tensor<device DT,dextents<int32_t,2>,tensor_inline>;
using S=tensor<device float,dextents<int32_t,2>,tensor_inline>;
T A(const_cast<device DT*>(X),dextents<int32_t,2>(K,M));
T B(const_cast<device DT*>(W),dextents<int32_t,2>(K,N));
S C(Y,dextents<int32_t,2>(N,M));
const int yc=threadgroup_position_in_grid.y*64;
const int xc=threadgroup_position_in_grid.x*128;
auto lhs=A.slice(0,yc);
auto rhs=B.slice(0,xc);
auto z=C.slice(xc,yc);
op.run(lhs,rhs,z);
"""


@cache
def _text_kernel():
    return mx.fast.metal_kernel(
        name="h3_ultrafast_text",
        input_names=["X", "W"],
        output_names=["Y"],
        source=TEXT_PROJECTION,
        header=_MPP_HEADER,
        compile_options={"math_mode": "safe"},
    )


def text_linear(x, w, bias=None):
    if (
        x.dtype != mx.float32
        or w.dtype != mx.bfloat16
        or x.ndim != 2
        or w.ndim != 2
        or x.shape[1] != w.shape[1]
        or w.shape[1] % 128
        or w.shape[0] % 128
    ):
        raise ValueError("Unexpected UltraFast language projection.")
    m, k = x.shape
    n = w.shape[0]
    if min(m, n, k) <= 0 or max(m * n, m * k, n * k) >= 2**31:
        raise ValueError("UltraFast language projection exceeds the address range.")
    y = _text_kernel()(
        inputs=[x.astype(mx.float16), w.astype(mx.float16)],
        template=[("M", m), ("N", n), ("K", k), ("DT", mx.float16)],
        grid=(n, (m + 63) // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float32],
    )[0]
    return y if bias is None else y + bias


def text_attention(q, k, v):
    def hd(x):
        return x.transpose(1, 0, 2)[None].astype(mx.float16)

    ans = mx.fast.scaled_dot_product_attention(
        hd(q), hd(k), hd(v), scale=q.shape[-1] ** -0.5, mask="causal"
    )
    return ans[0].transpose(1, 0, 2).astype(mx.float32)


CORE = r"""
using namespace mpp::tensor_ops;
constexpr int groups=1;
constexpr int cap=BM*BN/(SG*32);
constexpr auto desc=matmul2d_descriptor(BM,BN,static_cast<int>(dynamic_extent),false,true,false,matmul2d_descriptor::mode::multiply);
matmul2d<desc,execution_simdgroups<SG>> op;
using A=tensor<device int8_t,dextents<int32_t,2>,tensor_inline>;
A a(const_cast<device int8_t*>(X),dextents<int32_t,2>(K,M));
A b(const_cast<device int8_t*>(W),dextents<int32_t,2>(K,N));
const int r0=threadgroup_position_in_grid.y*BM;
const int c0=threadgroup_position_in_grid.x*BN;
auto left=a.slice(0,r0);
auto right=b.slice(0,c0);
auto c=op.template get_destination_cooperative_tensor<decltype(left),decltype(right),int32_t>();
if(c.get_capacity()!=cap) return;
int ri[cap],ci[cap];
float acc[cap];
#pragma clang loop unroll(full)
for(int i=0;i<cap;i++){
    auto id=c.get_multidimensional_index(ushort(i));
    ri[i]=r0+int(id[1]);ci[i]=c0+int(id[0]);acc[i]=0;
}
for(int g=0;g<groups;g++){
    auto u=a.slice(g*G,r0);
    auto v=b.slice(g*G,c0);
    op.run(u,v,c);
    #pragma clang loop unroll(full)
    for(int i=0;i<cap;i++){
        const float sx=SX[min(ri[i],M-1)*groups+g];
        const float sw=SW[min(ci[i],N-1)*groups+g];
        acc[i]+=float(c[ushort(i)])*(sx*sw);
    }
}
#pragma clang loop unroll(full)
for(int i=0;i<cap;i+=4){
    const bool align=(ci[i]&3)==0 && ci[i]+3<N;
    const bool seq=ci[i+1]==ci[i]+1 && ci[i+2]==ci[i]+2 && ci[i+3]==ci[i]+3;
    const bool row=ri[i+1]==ri[i] && ri[i+2]==ri[i] && ri[i+3]==ri[i];
    if(align && seq && row){
        if(ri[i]<M){
            const long id=long(ri[i])*N+ci[i];
            *((device bfloat4*)(Y+id))=bfloat4(float4(acc[i],acc[i+1],acc[i+2],acc[i+3]));
        }
    } else {
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            if(ri[i+j]<M && ci[i+j]<N)Y[long(ri[i+j])*N+ci[i+j]]=bfloat(acc[i+j]);
        }
    }
}
"""


PACK = r"""
threadgroup float peaks[32];
const uint row=threadgroup_position_in_grid.x;
const uint worker=thread_index_in_threadgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint lane=thread_index_in_simdgroup;
const uint width=K/4;
constexpr uint VECTORS=(K/4+THREADS-1)/THREADS;
bfloat4 packed[VECTORS];
float m=0;
#pragma clang loop unroll(full)
for (ushort j=0;j<VECTORS;j++){
    const uint c=worker+j*THREADS;
    bfloat4 u=bfloat4(0);
    if(c<width){
        const uint pos=row*(GLU?2*width:width)+c;
        u=((const device bfloat4*)X)[pos];
        if constexpr(GLU){
            const ushort4 bits=((const device ushort4*)X)[pos+width];
            u*=bfloat4(Lut[bits.x],Lut[bits.y],Lut[bits.z],Lut[bits.w]);
        }
    }
    packed[j]=u;
    const float4 z=abs(float4(u));
    m=max(m,max(max(z.x,z.y),max(z.z,z.w)));
}
m=simd_max(m);
if(lane==0)peaks[sg]=m;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float top=simd_max(lane<THREADS/32?peaks[lane]:0.0f);
if(worker==0)S[row]=top/127.0f;
const float inv=top>0?127.0f/top:0.0f;
#pragma clang loop unroll(full)
for (ushort j=0;j<VECTORS;j++){
    const uint col=worker+j*THREADS;
    if(col<width){
        const float4 code=clamp(rint(float4(packed[j])*inv),float4(-127),float4(127));
        ((device char4*)Q)[row*width+col]=char4(code);
    }
}
"""


@cache
def _signed_kernels():
    opts = dict(compile_options={"math_mode": "safe"})
    return (
        mx.fast.metal_kernel(
            name="h3_ultrafast_row_pack",
            input_names=["X", "Lut"],
            output_names=["Q", "S"],
            source=PACK,
            **opts,
        ),
        mx.fast.metal_kernel(
            name="h3_ultrafast_row_project",
            input_names=["X", "SX", "W", "SW"],
            output_names=["Y"],
            header=_MPP_HEADER,
            source=CORE,
            **opts,
        ),
    )


class SignedProjection:
    """One scale per row, with a shared pack for each Q, K, V triple."""

    def __init__(self):
        self.calls = self.pack_calls = 0
        self.pack_op, self.dot = _signed_kernels()

    def _pack(self, x, glu=False):
        m, w = x.shape
        k = w // 2 if glu else w
        if (
            k % 128
            or k > 14336
            or x.dtype != mx.bfloat16
            or m * w >= 2**31
            or min(m, k) <= 0
            or glu
            and 2 * k != w
        ):
            raise ValueError("Invalid UltraFast BF16 input matrix.")
        return self.pack_op(
            inputs=[mx.contiguous(x), _silu_table()],
            template=[("THREADS", 1024), ("K", k), ("GLU", glu)],
            grid=(m * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(m, k), (m, 1)],
            output_dtypes=[mx.int8, mx.float32],
        )

    def prepare(self, weight):
        spec = weight.spec
        if spec.mode != "affine" or spec.group_size != 64 or spec.bits != 8:
            raise ValueError("UltraFast requires the prepared affine INT8 group64 model.")
        z = mx.dequantize(
            weight.weight,
            weight.scales,
            weight.biases,
            group_size=64,
            bits=8,
            mode="affine",
            dtype=mx.bfloat16,
        )
        prepared = self._pack(z)
        mx.eval(prepared)
        return prepared

    def pack(self, x):
        self.pack_calls += 1
        return self._pack(x)

    def pack_swiglu(self, x):
        self.pack_calls += 1
        return self._pack(x, True)

    def project_packed(self, packed, prepared):
        x, sx = packed
        w, sw = prepared
        m, k = x.shape
        n = w.shape[0]
        if (
            k != w.shape[1]
            or sx.shape != (m, 1)
            or sw.shape != (n, 1)
            or n % 128
            or min(m, k, n) <= 0
            or k % 128
            or max(m * k, n * k, m * n) >= 2**31
            or x.dtype != mx.int8
            or w.dtype != mx.int8
            or sx.dtype != mx.float32
            or sw.dtype != mx.float32
        ):
            raise ValueError("Invalid UltraFast signed projection geometry.")
        self.calls += 1
        return self.dot(
            inputs=[x, sx, w, sw],
            template=[("K", k), ("N", n), ("M", m), ("G", k), ("BM", 64), ("BN", 128), ("SG", 4)],
            grid=(n, (m + 63) // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def __call__(self, x, prepared, *, packed=None):
        return self.project_packed(self.pack(x) if packed is None else packed, prepared)


ROW = r"""
threadgroup float partial[32];
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint u = thread_index_in_threadgroup;
const uint start = row * 1344;
const uint off = I[row] * 1344;
// Exactly 1,024 threads handle the 1,344 four-element vectors. Changing
// the thread count changes the reduction order and downstream VSA routing.
float4 values[2];
float squared = 0;
#pragma clang loop unroll(full)
for (uint j = 0; j < 2; ++j) {
    const uint c = u + j * 1024;
    if (c < 1344) {
        const float4 v = float4(((const device bfloat4*)X)[start + c]);
        values[j] = v;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) squared += v[k] * v[k];
    }
}
const float lane_sum = simd_sum(squared);
if (lane == 0) partial[sg] = lane_sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = simd_sum(partial[lane]);
const float inv = metal::precise::rsqrt(total / 5376.0f + Eps[0]);
#pragma clang loop unroll(full)
for (uint j = 0; j < 2; ++j) {
    const uint c = u + j * 1024;
    if (c < 1344) {
        const bfloat4 norm = bfloat4(values[j] * inv) * ((const device bfloat4*)W)[c];
        const bfloat4 scaled = norm * ((const device bfloat4*)S)[off + c];
        ((device bfloat4*)Y)[start + c] = scaled + ((const device bfloat4*)B)[off + c];
    }
}
"""


def normalize_modulate(x, weight, eps, scale, shift, indices):
    _check_rows(x, scale, indices)
    if (
        x.shape[1] != 5376
        or weight.shape != (5376,)
        or shift.shape != scale.shape
        or not weight.dtype == shift.dtype == mx.bfloat16
        or x.size >= 2**31
    ):
        raise ValueError("Unexpected Turbo normalization geometry or precision.")
    return _kernel("norm_modulate", "X W Eps I S B", ROW)(
        inputs=[x, weight, _eps(eps), indices, 1.0 + scale, shift],
        grid=(x.shape[0] * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.bfloat16],
    )[0]


MERGE = r"""
const uint i = thread_position_in_grid.x;
const uint row = i / (H*32);
const uint ch = i % (H*32);
const uint head = ch/32;
const uint pos = uint(I[row]);
const uint tile = pos/64;
const float4 coarse = ((const device float4*)Coarse)[(head*T+tile)*32+(ch%32)];
const float4 gate = float4(((const device bfloat4*)Gate)[i]);
const float4 fine = row<P ? float4(((const device bfloat4*)Prefix)[i])
                         : float4(((const device bfloat4*)Video)[(pos-B)*H*32+ch]);
const float4 product = coarse*gate;
((device bfloat4*)Y)[i] = bfloat4(fine + product);
"""


def combine(coarse, gate, geometry, prefix, video):
    """Read the fine and gated coarse components directly in delivery order."""
    rows, heads, dim = gate.shape
    if (
        geometry.tile_elems != 64
        or dim != 128
        or rows != geometry.total_seq_length
        or prefix.shape != (geometry.prefix_length, heads, dim)
        or video.shape != (geometry.num_video_tiles * 64, heads, dim)
        or coarse.shape != (heads, geometry.num_tiles, dim)
        or not prefix.dtype == video.dtype == gate.dtype == mx.bfloat16
        or coarse.dtype != mx.float32
        or geometry.untile_index.dtype != mx.int32
        or geometry.untile_index.shape != (rows,)
    ):
        raise ValueError("Unexpected Turbo attention output geometry or precision.")
    return _run(
        "combine",
        "Coarse Gate Prefix Video I",
        MERGE,
        [coarse, gate, prefix, video, geometry.untile_index],
        gate.shape,
        [
            ("H", heads),
            ("T", geometry.num_tiles),
            ("P", geometry.prefix_length),
            ("B", geometry.num_prefix_tiles * 64),
        ],
    )


class UltraFastOps(TurboOps):
    """Use the same transformer block with the draft projection format."""

    ultrafast = True
    forecast = None
    capture = None

    def normalize_and_pack(self, x, weight, eps, scale, shift, indices, *, gate=None, residual=None):
        if (gate is None) != (residual is None):
            raise ValueError("Incomplete residual modulation.")
        if residual is not None:
            x = add_residual(x, gate, residual, indices)
        normed = normalize_modulate(x, weight, eps, scale, shift, indices)
        return (normed if residual is None else x), self.dispatch.projection.pack(normed)

    def combine(self, coarse, gate, geometry, prefix, video):
        fine = video[geometry.num_prefix_tiles * 64 :]
        result = combine(coarse, gate, geometry, prefix, fine)
        return self.dispatch.projection.pack(result.reshape(len(result), -1))

    def project_attention(self, weights, packed):
        return self._project(packed, weights["attn.to_out.0.weight"])
