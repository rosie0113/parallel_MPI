#include <iostream>
#include <string>
#include <cstring>
#include <arm_neon.h>
using namespace std;

// 定义了Byte，便于使用
typedef unsigned char Byte;
// 定义了32比特
typedef unsigned int bit32;

// MD5的一系列参数。参数是固定的，其实你不需要看懂这些
#define s11 7
#define s12 12
#define s13 17
#define s14 22
#define s21 5
#define s22 9
#define s23 14
#define s24 20
#define s31 4
#define s32 11
#define s33 16
#define s34 23
#define s41 6
#define s42 10
#define s43 15
#define s44 21

// =========================================================================
// 优化 1:去除inline，全部改为纯粹的宏替换，强制内联
// =========================================================================
#define F(x, y, z) (((x) & (y)) | ((~x) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & (~z)))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | (~z)))

#define F_NEON(x, y, z) (vorrq_u32(vandq_u32((x), (y)), vandq_u32(vmvnq_u32(x), (z))))
#define G_NEON(x, y, z) (vorrq_u32(vandq_u32((x), (z)), vandq_u32((y), vmvnq_u32(z))))
#define H_NEON(x, y, z) (veorq_u32(veorq_u32((x), (y)), (z)))
#define I_NEON(x, y, z) (veorq_u32((y), vorrq_u32((x), vmvnq_u32(z))))

// 串行左移宏
#define ROTATELEFT(num, n) (((num) << (n)) | ((num) >> (32-(n))))
#define LEFT_ROTATE(x, n) (((x) << (n)) | ((x) >> (32 - (n))))

// 并行左移宏（利用 NEON 的 vshlq_n_u32 和 vshrq_n_u32）
#define ROTATELEFT_NEON(x, n) (vorrq_u32(vshlq_n_u32((x), (n)), vshrq_n_u32((x), 32 - (n))))


// =========================================================================
// 优化 2: 嵌套合并加法，消灭临时变量，强迫 -O0 动用物理寄存器
// =========================================================================
#define FF(a, b, c, d, x, s, ac) { \
    (a) += F ((b), (c), (d)) + (x) + (bit32)(ac); \
    (a) = LEFT_ROTATE ((a), (s)); \
    (a) += (b); \
  }
#define GG(a, b, c, d, x, s, ac) { \
    (a) += G ((b), (c), (d)) + (x) + (bit32)(ac); \
    (a) = LEFT_ROTATE ((a), (s)); \
    (a) += (b); \
  }
#define HH(a, b, c, d, x, s, ac) { \
    (a) += H ((b), (c), (d)) + (x) + (bit32)(ac); \
    (a) = LEFT_ROTATE ((a), (s)); \
    (a) += (b); \
  }
#define II(a, b, c, d, x, s, ac) { \
    (a) += I ((b), (c), (d)) + (x) + (bit32)(ac); \
    (a) = LEFT_ROTATE ((a), (s)); \
    (a) += (b); \
  }

#define FF_NEON(a, b, c, d, x, s, ac) { \
    (a) = vaddq_u32(vaddq_u32((a), F_NEON((b), (c), (d))), vaddq_u32((x), vdupq_n_u32(ac))); \
    (a) = ROTATELEFT_NEON((a), (s)); \
    (a) = vaddq_u32((a), (b)); \
}

#define GG_NEON(a, b, c, d, x, s, ac) { \
    (a) = vaddq_u32(vaddq_u32((a), G_NEON((b), (c), (d))), vaddq_u32((x), vdupq_n_u32(ac))); \
    (a) = ROTATELEFT_NEON((a), (s)); \
    (a) = vaddq_u32((a), (b)); \
}

#define HH_NEON(a, b, c, d, x, s, ac) { \
    (a) = vaddq_u32(vaddq_u32((a), H_NEON((b), (c), (d))), vaddq_u32((x), vdupq_n_u32(ac))); \
    (a) = ROTATELEFT_NEON((a), (s)); \
    (a) = vaddq_u32((a), (b)); \
}

#define II_NEON(a, b, c, d, x, s, ac) { \
    (a) = vaddq_u32(vaddq_u32((a), I_NEON((b), (c), (d))), vaddq_u32((x), vdupq_n_u32(ac))); \
    (a) = ROTATELEFT_NEON((a), (s)); \
    (a) = vaddq_u32((a), (b)); \
}

void MD5Hash(string input, bit32 *state);
void MD5Hash_NEON(string inputs[4], bit32 states[4][4]);