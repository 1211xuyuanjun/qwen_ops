import tilelang
import tilelang.language as T

def fast_log2_ceil(x):
    """Compute ceil(log2(x)) via IEEE 754 bit manipulation. Avoids slow log/ceil intrinsics."""
    bits_x = T.reinterpret("uint32", x)
    exp_x = (bits_x >> 23) & 0xFF
    man_bits = bits_x & ((1 << 23) - 1)
    return T.Cast("int32", exp_x - 127 + T.if_then_else(man_bits != 0, 1, 0))


def fast_pow2(x):
    """Compute 2^x for integer x via IEEE 754 bit manipulation."""
    bits_x = (x + 127) << 23
    return T.reinterpret("float32", bits_x)


def fast_round_scale(amax, fp8_max_inv):
    return fast_pow2(fast_log2_ceil(amax * fp8_max_inv))


@tilelang.jit(out_idx=[5])
def kv_compress_norm_rope(
    coff,
    head_dim, # 512
    head_bytes,
    compress_ratio,
    num_block,
    block_size,
    kv_block_size,
    max_num_block_per_req,
    max_model_len,
    overlap,
    rope_head_dim,
    rms_norm_eps,
    threads,
):
    num_token = T.symbolic("num_token")
    num_req = T.symbolic("num_req")
    
    group_size = 64
    fp8_min = -448
    fp8_max = 448
    fp8_max_inv = 1 / fp8_max


    @T.prim_func
    def kernel(
        state_cache: T.Tensor([num_block, block_size, (1 + overlap) * coff * head_dim], "float32"),
        token_to_req_indicex: T.Tensor([num_token], "int32"),
        block_table: T.Tensor([num_req, max_num_block_per_req], "int32"),
        position: T.Tensor([num_token], "int32"),
        cos_sin_cache: T.Tensor([max_model_len, rope_head_dim], "float32"),
        kv_cache: T.Tensor([num_block, kv_block_size, head_bytes], "uint8"),
        slot_mapping: T.Tensor([num_token], "int32"),
        rms_norm_weight: T.Tensor([head_dim], "float32"),
    ):
        with T.Kernel(num_token, threads=threads) as bx:
            score_shared = T.alloc_shared([(1 + overlap) * compress_ratio, head_dim], "float32")
            kv_shared = T.alloc_shared([(1 + overlap) * compress_ratio, head_dim], "float32")
            cos_shared = T.alloc_shared([head_dim // 2], "float32")
            sin_shared = T.alloc_shared([head_dim // 2], "float32")
            rms_norm_weight_shared = T.alloc_shared([head_dim], "float32")
            
            score_max_or_sum = T.alloc_shared([head_dim], "float32")
            score_exp = T.alloc_shared([(1 + overlap) * compress_ratio, head_dim], "float32")
            softmax = T.alloc_shared([(1 + overlap) * compress_ratio, head_dim], "float32")
            compressed_kv = T.alloc_shared([head_dim], "float32")
            norm_kv = T.alloc_shared([head_dim], "float32")
            variance_buf = T.alloc_shared([head_dim], "float32")
            variance_sum = T.alloc_shared([1], "float32")
            even = T.alloc_shared([head_dim // 2], "float32")
            odd = T.alloc_shared([head_dim // 2], "float32")
            new_even = T.alloc_shared([head_dim // 2], "float32")
            new_odd = T.alloc_shared([head_dim // 2], "float32")
            quant_kv = T.alloc_fragment([group_size], "bfloat16")
            max_local = T.alloc_fragment([1], "float32")


            
            if (position[bx] + 1) % compress_ratio == 0:
                req_idx = token_to_req_indicex[bx]
                # if compress_ratio == 4, start = token_pos - 8 + 1
                # if compress_ratio == 128, start = token_pos - 128 + 1
                start = position[bx] - (1 + overlap) * compress_ratio + 1
                
                for i, j in T.Parallel((1 + overlap) * compress_ratio, head_dim):
                    pos = start + i
                    block_number = block_table[req_idx, pos // block_size]
                    if pos < 0:
                        score_shared[i, j] = -T.infinity("float32")
                        kv_shared[i, j] = 0.0
                    elif pos >= 0 and pos < compress_ratio:
                        # if compress_ratio == 4, state_cache = [kv(512 * 2), score(512 * 2)]
                        # if compress_ratio == 128, state_cache = [kv(512), score(512)]
                        # if compress_ratio == 4, kv_shared = state_cache[block_number, pos % block_size, :head_dim] 前4个token 前半段
                        # if compress_ratio == 4, score_shared = state_cache[block_number, pos % block_size, 2 * head_dim : 2 * head_dim + head_dim] 前4个token 前半段
                        # if compress_ratio == 128, kv_shared = state_cache[block_number, pos % block_size, :head_dim] 
                        # if compress_ratio == 128, score_shared = state_cache[block_number, pos % block_size, head_dim:]
                        score_shared[i, j] = state_cache[block_number, pos % block_size, coff * head_dim + j]
                        kv_shared[i, j] = state_cache[block_number, pos % block_size, j]
                    else:
                        # if compress_ratio == 4, kv_shared = state_cache[block_number, pos % block_size, head_dim:2 * head_dim] 后4个token 后半段
                        # if compress_ratio == 4, score_shared = state_cache[block_number, pos % block_size, 2 * head_dim + head_dim:] 后4个token 后半段
                        score_shared[i, j] = state_cache[block_number, pos % block_size, coff * head_dim + head_dim + j]
                        kv_shared[i, j] = state_cache[block_number, pos % block_size, head_dim + j]
                
                # 计算softmax
                T.reduce_max(score_shared, score_max_or_sum, dim=0)
                for i, j in T.Parallel((1 + overlap) * compress_ratio, head_dim):
                    score_exp[i, j] = T.exp(score_shared[i, j] - score_max_or_sum[j])
                T.reduce_sum(score_exp, score_max_or_sum, dim=0)  
                for i, j in T.Parallel((1 + overlap) * compress_ratio, head_dim):
                    softmax[i, j] = score_exp[i, j] / score_max_or_sum[j]
                for i, j in T.Parallel((1 + overlap) * compress_ratio, head_dim):
                    score_exp[i, j] = kv_shared[i, j] * softmax[i, j]
                T.reduce_sum(score_exp, compressed_kv, dim=0)

                # 计算rms norm
                T.copy(rms_norm_weight, rms_norm_weight_shared)
                for k in T.Parallel(head_dim):
                    variance_buf[k] = compressed_kv[k] * compressed_kv[k]
                T.reduce_sum(variance_buf, variance_sum, dim=0)
                variance = variance_sum[0]
                mean = T.rsqrt(variance/head_dim + rms_norm_eps)
                for k in T.Parallel(head_dim):
                    norm_kv[k] = compressed_kv[k] * mean * rms_norm_weight_shared[k]
                
                # RoPE
                nope_head_dim = head_dim - rope_head_dim
                num_pairs = head_dim // 2
                nope_pairs = nope_head_dim // 2
                pair = T.reshape(norm_kv, (num_pairs, 2))
                for i in T.Parallel(num_pairs):
                    even[i] = pair[i, 0]
                    odd[i] = pair[i, 1]
                compressed_pos = (position[bx] // compress_ratio) * compress_ratio
                for i in T.Parallel(num_pairs):
                    rope_idx = i - nope_pairs
                    if rope_idx < 0:
                        cos_shared[i] = 1.0
                        sin_shared[i] = 0.0
                    else:
                        cos_shared[i] = cos_sin_cache[compressed_pos, rope_idx]
                        sin_shared[i] = cos_sin_cache[compressed_pos, rope_head_dim // 2 + rope_idx]
                for i in T.Parallel(num_pairs):
                    new_even[i] = even[i] * cos_shared[i] - odd[i] * sin_shared[i]
                    new_odd[i] = odd[i] * cos_shared[i] + even[i] * sin_shared[i]
                    pair[i, 0] = new_even[i]
                    pair[i, 1] = new_odd[i]
                norm_kv = T.reshape(pair, (head_dim,))
                kv_block_idx = slot_mapping[bx] // kv_block_size
                kv_pos_in_block = slot_mapping[bx] % kv_block_size
                for i in T.Parallel(group_size):
                    bf16_val = T.Cast("bfloat16", norm_kv[nope_head_dim + i])
                    uint16_val = T.reinterpret("uint16", bf16_val)
                    low_byte = uint16_val & 0xFF
                    high_byte = (uint16_val >> 8) & 0xFF
                    # 写入 2 个字节
                    kv_cache[kv_block_idx, kv_pos_in_block, 448 + i*2] = low_byte
                    kv_cache[kv_block_idx, kv_pos_in_block, 448 + i*2 + 1] = high_byte
                # bf16 roundtrip for NoPE part (match reference numerics)
                for j in T.Parallel(nope_head_dim):
                    bf16_val = T.Cast("bfloat16", norm_kv[j])
                    norm_kv[j] = T.Cast("float32", bf16_val)

                # Quantize NoPE part with UE8M0 block-scaled FP8
                num_quant = T.ceildiv(head_dim, group_size)
                for i in T.Pipelined(num_quant):
                    if i < num_quant - 1:
                        T.copy(norm_kv[i * group_size:(i + 1) * group_size], quant_kv)
                        T.reduce_absmax(quant_kv, max_local)
                        amax = T.max(max_local[0], 1e-4)
                        exponent = fast_log2_ceil(amax * fp8_max_inv)
                        scale = fast_pow2(exponent)
                        for j in T.Parallel(group_size):
                            x_scaled = norm_kv[i * group_size + j] / scale
                            x_clamped = T.clamp(x_scaled, fp8_min, fp8_max)
                            fp8_val = T.Cast("float8_e4m3", x_clamped)
                            uint8_val = T.reinterpret("uint8", fp8_val)
                            kv_cache[kv_block_idx, kv_pos_in_block, i * group_size + j] = uint8_val
                        # UE8M0 scale: store (exponent + 127) as uint8
                        ue8m0_byte = T.Cast("uint8", exponent + 127)
                        kv_cache[kv_block_idx, kv_pos_in_block, head_bytes - num_quant + i] = ue8m0_byte
                    else:
                        kv_cache[kv_block_idx, kv_pos_in_block, head_bytes - num_quant + i] = 0

    return kernel


