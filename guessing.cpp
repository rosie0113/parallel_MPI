#include "PCFG.h"
#include <cstdint>         
using namespace std;
#include <algorithm>
#include <mpi.h>

extern int mpi_rank;
extern int mpi_size;

bool ComparePTProb(const PT& a, const PT& b) {
    return a.prob < b.prob;
}
typedef uint32_t bit32;
extern void MD5Hash_NEON(string inputs[4], bit32 states[4][4]);

void PriorityQueue::CalProb(PT &pt)
{
    pt.prob = pt.preterm_prob;
    int index = 0;
    for (int idx : pt.curr_indices)
    {
        if (pt.content[index].type == 1) {
            pt.prob *= m.letters[m.FindLetter(pt.content[index])].ordered_freqs[idx];
            pt.prob /= m.letters[m.FindLetter(pt.content[index])].total_freq;
        }
        if (pt.content[index].type == 2) {
            pt.prob *= m.digits[m.FindDigit(pt.content[index])].ordered_freqs[idx];
            pt.prob /= m.digits[m.FindDigit(pt.content[index])].total_freq;
        }
        if (pt.content[index].type == 3) {
            pt.prob *= m.symbols[m.FindSymbol(pt.content[index])].ordered_freqs[idx];
            pt.prob /= m.symbols[m.FindSymbol(pt.content[index])].total_freq;
        }
        index += 1;
    }
}

void PriorityQueue::init()
{
    for (PT pt : m.ordered_pts)
    {
        for (segment seg : pt.content)
        {
            if (seg.type == 1) pt.max_indices.emplace_back(m.letters[m.FindLetter(seg)].ordered_values.size());
            if (seg.type == 2) pt.max_indices.emplace_back(m.digits[m.FindDigit(seg)].ordered_values.size());
            if (seg.type == 3) pt.max_indices.emplace_back(m.symbols[m.FindSymbol(seg)].ordered_values.size());
        }
        pt.preterm_prob = float(m.preterm_freq[m.FindPT(pt)]) / m.total_preterm;
        CalProb(pt);
        priority.emplace_back(pt);
    }
    std::make_heap(priority.begin(), priority.end(), ComparePTProb);
}

// 废弃旧的 PopNext 机制，现在队列调度完全由 Master 在 main.cc 中接管
void PriorityQueue::PopNext() { } 

vector<PT> PT::NewPTs()
{
    vector<PT> res;
    if (content.size() == 1) return res;
    else
    {
        int init_pivot = pivot;
        for (int i = pivot; i < curr_indices.size() - 1; i += 1)
        {
            curr_indices[i] += 1;
            if (curr_indices[i] < max_indices[i]) {
                pivot = i;
                res.emplace_back(*this);
            }
            curr_indices[i] -= 1;
        }
        pivot = init_pivot;
        return res;
    }
}

// =========================================================================
// Worker 专属引擎：接到任务后，无脑生成该 PT 包含的所有口令
// =========================================================================
void PriorityQueue::Generate(PT pt)
{
    CalProb(pt);

    int total_items = 0;
    if (pt.content.size() == 1) total_items = pt.max_indices[0];
    else total_items = pt.max_indices[pt.content.size() - 1];

    if (total_items <= 0) return;

    // 1. 拼接公共前缀
    string prefix = "";
    if (pt.content.size() > 1) {
        int seg_idx = 0;
        for (int idx : pt.curr_indices) {
            if (pt.content[seg_idx].type == 1) prefix += m.letters[m.FindLetter(pt.content[seg_idx])].ordered_values[idx];
            if (pt.content[seg_idx].type == 2) prefix += m.digits[m.FindDigit(pt.content[seg_idx])].ordered_values[idx];
            if (pt.content[seg_idx].type == 3) prefix += m.symbols[m.FindSymbol(pt.content[seg_idx])].ordered_values[idx];
            seg_idx += 1;
            if (seg_idx == pt.content.size() - 1) break;
        }
    }

    // 2. 找到尾部 Segment
    segment *a;
    int last_idx = pt.content.size() - 1;
    if (pt.content[last_idx].type == 1) a = &m.letters[m.FindLetter(pt.content[last_idx])];
    if (pt.content[last_idx].type == 2) a = &m.digits[m.FindDigit(pt.content[last_idx])];
    if (pt.content[last_idx].type == 3) a = &m.symbols[m.FindSymbol(pt.content[last_idx])];

    // 3. 剥离了所有的进程分块逻辑，纯血全量生成！
    for (int i = 0; i < total_items; i++) {
        guesses.push_back(prefix + a->ordered_values[i]);
    }
}