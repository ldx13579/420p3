from typing import List, Tuple, Optional

GF256_EXP = [0] * 512
GF256_LOG = [0] * 256

def _init_gf_tables():
    x = 1
    for i in range(255):
        GF256_EXP[i] = x
        GF256_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11d
    for i in range(255, 512):
        GF256_EXP[i] = GF256_EXP[i - 255]

_init_gf_tables()


def gf_add(x: int, y: int) -> int:
    return x ^ y


def gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return GF256_EXP[(GF256_LOG[x] + GF256_LOG[y]) % 255]


def gf_pow(x: int, power: int) -> int:
    if x == 0:
        return 0
    return GF256_EXP[(GF256_LOG[x] * power) % 255]


def gf_inverse(x: int) -> int:
    return GF256_EXP[255 - GF256_LOG[x]]


def gf_poly_scale(p: List[int], x: int) -> List[int]:
    return [gf_mul(c, x) for c in p]


def gf_poly_add(p: List[int], q: List[int]) -> List[int]:
    result = [0] * max(len(p), len(q))
    for i in range(len(p)):
        result[len(result) - len(p) + i] = p[i]
    for i in range(len(q)):
        result[len(result) - len(q) + i] = gf_add(result[len(result) - len(q) + i], q[i])
    while len(result) > 1 and result[0] == 0:
        result.pop(0)
    return result


def gf_poly_mul(p: List[int], q: List[int]) -> List[int]:
    result = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] = gf_add(result[i + j], gf_mul(a, b))
    return result


def gf_poly_eval(p: List[int], x: int) -> int:
    y = p[0]
    for coeff in p[1:]:
        y = gf_add(gf_mul(y, x), coeff)
    return y


def rs_generator_poly(nsym: int) -> List[int]:
    g = [1]
    for i in range(nsym):
        g = gf_poly_mul(g, [1, gf_pow(2, i)])
    return g


def rs_encode_msg(msg: List[int], nsym: int) -> List[int]:
    gen = rs_generator_poly(nsym)
    msg_padded = msg + [0] * nsym
    
    for i in range(len(msg)):
        coef = msg_padded[i]
        if coef != 0:
            for j in range(1, len(gen)):
                msg_padded[i + j] = gf_add(msg_padded[i + j], gf_mul(gen[j], coef))
    
    return msg + msg_padded[len(msg):]


def rs_calc_syndromes(msg: List[int], nsym: int) -> List[int]:
    synd = [0] * nsym
    for i in range(nsym):
        synd[i] = gf_poly_eval(msg, gf_pow(2, i))
    return [0] + synd


def rs_find_errata_locator(e_pos: List[int]) -> List[int]:
    e_loc = [1]
    for p in e_pos:
        e_loc = gf_poly_mul(e_loc, [gf_pow(2, p), 1])
    return e_loc


def rs_find_error_evaluator(synd: List[int], err_loc: List[int], nsym: int) -> List[int]:
    _, remainder = gf_poly_div(gf_poly_mul(synd[1:], err_loc), [1] + [0] * nsym)
    return remainder


def gf_poly_div(dividend: List[int], divisor: List[int]) -> Tuple[List[int], List[int]]:
    msg_out = list(dividend)
    normalizer = divisor[0]
    
    for i in range(len(dividend) - len(divisor) + 1):
        coef = msg_out[i]
        if coef != 0:
            for j in range(1, len(divisor)):
                if divisor[j] != 0:
                    msg_out[i + j] = gf_add(msg_out[i + j], gf_mul(divisor[j], coef))
    
    separator = -(len(divisor) - 1)
    return msg_out[:separator], msg_out[separator:]


def rs_find_error_locator(synd: List[int], nsym: int, erase_count: int = 0) -> Optional[List[int]]:
    err_loc = [1]
    old_loc = [1]
    
    synd_shift = len(synd) - nsym
    
    for i in range(nsym - erase_count):
        k = i + synd_shift
        
        delta = synd[k]
        for j in range(1, len(err_loc)):
            delta = gf_add(delta, gf_mul(err_loc[len(err_loc) - 1 - j], synd[k - j]))
        
        old_loc = old_loc + [0]
        
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = gf_poly_scale(old_loc, delta)
                old_loc = gf_poly_scale(err_loc, gf_inverse(delta))
                err_loc = new_loc
            
            err_loc = gf_poly_add(err_loc, gf_poly_scale(old_loc, delta))
    
    err_count = len(err_loc) - 1
    if (err_count - erase_count) * 2 + erase_count > nsym:
        return None
    
    return err_loc


def rs_find_errors(err_loc: List[int], nmess: int) -> List[int]:
    err = []
    for i in range(nmess):
        if gf_poly_eval(err_loc, gf_pow(2, i)) == 0:
            err.append(nmess - 1 - i)
    if len(err) != len(err_loc) - 1:
        return []
    return err


def rs_correct_errata(msg: List[int], synd: List[int], err_pos: List[int]) -> List[int]:
    coef_pos = [len(msg) - 1 - p for p in err_pos]
    err_loc = rs_find_errata_locator(coef_pos)
    err_eval = rs_find_error_evaluator(synd[::-1], err_loc[::-1], len(err_loc) - 1)[::-1]
    
    if len(err_eval) == 0:
        return msg
    
    X = []
    for p in err_pos:
        l = len(msg) - 1 - p
        X.append(gf_pow(2, -l % 255))
    
    E = [0] * len(msg)
    for i, Xi in enumerate(X):
        Xi_inv = gf_inverse(Xi)
        
        err_loc_prime_tmp = []
        for j, Xj in enumerate(X):
            if i != j:
                err_loc_prime_tmp.append(gf_add(1, gf_mul(Xi_inv, Xj)))
        
        err_loc_prime = 1
        for coef in err_loc_prime_tmp:
            err_loc_prime = gf_mul(err_loc_prime, coef)
        
        y = gf_poly_eval(err_eval[::-1], Xi_inv)
        y = gf_mul(gf_pow(Xi, 1), y)
        
        if err_loc_prime == 0:
            magnitude = 0
        else:
            magnitude = gf_mul(y, gf_inverse(err_loc_prime))
        
        E[err_pos[i]] = magnitude
    
    for i, e in enumerate(E):
        msg[i] = gf_add(msg[i], e)
    
    return msg


def rs_forney_syndromes(synd: List[int], pos: List[int], nmess: int) -> List[int]:
    erase_pos_reversed = [nmess - 1 - p for p in pos]
    
    fsynd = synd[1:]
    for i in range(len(erase_pos_reversed)):
        x = gf_pow(2, erase_pos_reversed[i])
        x_inv = gf_inverse(x)
        
        for j in range(len(fsynd) - 1):
            fsynd[j] = gf_add(fsynd[j + 1], gf_mul(fsynd[j], x_inv))
        fsynd.pop()
    
    return fsynd


def rs_decode_msg(msg: List[int], nsym: int, erase_pos: Optional[List[int]] = None) -> Tuple[List[int], int]:
    if erase_pos is None:
        erase_pos = []
    
    msg_out = list(msg)
    
    if len(erase_pos) > 0:
        for e_pos in erase_pos:
            if 0 <= e_pos < len(msg_out):
                msg_out[e_pos] = 0
    
    synd = rs_calc_syndromes(msg_out, nsym)
    
    if max(synd) == 0:
        return msg_out[:-nsym] if len(msg_out) > nsym else msg_out, 0
    
    if len(erase_pos) > 0:
        fsynd = rs_forney_syndromes(synd, erase_pos, len(msg_out))
    else:
        fsynd = synd[1:]
    
    err_loc = rs_find_error_locator(synd, nsym, len(erase_pos))
    
    if err_loc is None:
        return msg_out[:-nsym] if len(msg_out) > nsym else msg_out, -1
    
    err_pos = rs_find_errors(err_loc[::-1], len(msg_out))
    
    if len(err_pos) == 0:
        return msg_out[:-nsym] if len(msg_out) > nsym else msg_out, -1
    
    total_errors = len(err_pos) + len(erase_pos)
    
    corrected = rs_correct_errata(msg_out, synd, err_pos + erase_pos)
    
    return corrected[:-nsym] if len(corrected) > nsym else corrected, total_errors


class ReedSolomon:
    def __init__(self, nsym: int = 10):
        self.nsym = nsym
    
    def encode(self, data: List[int]) -> List[int]:
        return rs_encode_msg(data, self.nsym)
    
    def decode(self, data: List[int], erase_pos: Optional[List[int]] = None) -> Tuple[List[int], int]:
        return rs_decode_msg(data, self.nsym, erase_pos)


class ErrorCorrection:
    EC_LEVELS = {
        'L': 7,
        'M': 10,
        'Q': 13,
        'H': 17
    }
    
    def __init__(self, error_correction_level: str = 'M', ec_level: Optional[str] = None):
        if ec_level is not None:
            error_correction_level = ec_level
        
        self.level = error_correction_level
        self.nsym = self.EC_LEVELS.get(error_correction_level, 10)
        self.rs = ReedSolomon(nsym=self.nsym)
    
    def encode(self, data: bytes) -> bytes:
        data_list = list(data)
        encoded = self.rs.encode(data_list)
        return bytes(encoded)
    
    def encode_with_block(self, data: bytes, block_size: int = 100) -> List[bytes]:
        blocks = []
        for i in range(0, len(data), block_size):
            block = data[i:i + block_size]
            encoded = self.encode(block)
            blocks.append(encoded)
        return blocks
    
    def decode(self, encoded_data: bytes) -> Tuple[bytes, int]:
        data_list = list(encoded_data)
        decoded, num_errors = self.rs.decode(data_list)
        return bytes(decoded), num_errors
    
    def decode_block(self, encoded_block: bytes) -> Tuple[bytes, int]:
        return self.decode(encoded_block)


def binary_to_bytes(binary_str: str) -> bytes:
    padding = 8 - (len(binary_str) % 8)
    if padding != 8:
        binary_str = binary_str + '0' * padding
    
    byte_list = []
    for i in range(0, len(binary_str), 8):
        byte = int(binary_str[i:i + 8], 2)
        byte_list.append(byte)
    
    return bytes(byte_list)


def bytes_to_binary(data: bytes) -> str:
    binary_str = ''
    for byte in data:
        binary_str += format(byte, '08b')
    return binary_str
