#include "PCFG.h"
#include <cstdint>         
using namespace std;
#include <algorithm> // 引入堆算法

static vector<PT> pt_pool;
static vector<int> base_idx_pool;
static int current_pool_items = 0;
// 定义一个比较器，用于构建最大堆让 prob 最大的 PT 永远在最上面
bool ComparePTProb(const PT& a, const PT& b) {
    return a.prob < b.prob;
}
typedef uint32_t bit32;
extern void MD5Hash_NEON(string inputs[4], bit32 states[4][4]);

// 保留压测开关，方便后续 OpenMP 传参
const int NUM_TOTAL_THREADS = 8; 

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
    // 用所有可能的PT，按概率降序填满整个优先队列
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

void PriorityQueue::PopNext()
{
    // 1. 把概率最大的 PT (堆顶) 交换到 vector 的最末尾，并维护剩余堆结构 (O(log N))
    std::pop_heap(priority.begin(), priority.end(), ComparePTProb);
    
    // 2. 拿到这个最高概率的 PT
    PT current_pt = priority.back();
    
    // 3. 极速删除队尾元素 (O(1) 复杂度，没有任何内存搬运！)
    priority.pop_back(); 

    // 4. 交给并行 / 串行引擎去生成口令
    Generate(current_pt);

    // 5. 生成衍生的新 PT
    vector<PT> new_pts = current_pt.NewPTs();
    for (PT pt : new_pts)
    {
        CalProb(pt);
        
        // 6. 把新 PT 放到队尾 (O(1))
        priority.push_back(pt);
        
        // 7. 让它在堆里自动“上浮”到正确的位置 (O(log N))
        std::push_heap(priority.begin(), priority.end(), ComparePTProb);
    }
}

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

void PriorityQueue::Generate(PT pt)
{
    CalProb(pt);

    // 1. 计算当前 PT 能生成多少口令
    int total_items = 0;
    if (pt.content.size() == 1) total_items = pt.max_indices[0];
    else total_items = pt.max_indices[pt.content.size() - 1];

    // 2. 提前无锁扩容
    int base_idx = guesses.size();
    guesses.resize(guesses.size() + total_items);
    total_guesses += total_items;

    // ====================================================
    // 3. 所有任务无差别入池,抛弃一切多余的分类判定
    // ====================================================
    pt_pool.push_back(pt);
    base_idx_pool.push_back(base_idx);
    current_pool_items += total_items;

    // 4. 攒够 100 万口令，只需触发一次 OpenMP 团队集结
    if (current_pool_items >= 1000000) {
        
        // OpenMP ：自动构建底层无锁任务分发队列，谁算完了谁就来拿下一个 PT
        #pragma omp parallel for schedule(dynamic, 1) num_threads(NUM_TOTAL_THREADS)
        for (int p = 0; p < pt_pool.size(); p++) {
            PT curr_pt = pt_pool[p];
            int curr_base = base_idx_pool[p];
            int items = (curr_pt.content.size() == 1) ? curr_pt.max_indices[0] : curr_pt.max_indices[curr_pt.content.size() - 1];
            
            alignas(64) string local_buf[4];
            bit32 local_states[4][4];
            int cnt = 0;

            // 统一的前缀生成逻辑
            string prefix = "";
            if (curr_pt.content.size() > 1) {
                int seg_idx = 0;
                for (int idx : curr_pt.curr_indices) {
                    if (curr_pt.content[seg_idx].type == 1) prefix += m.letters[m.FindLetter(curr_pt.content[seg_idx])].ordered_values[idx];
                    if (curr_pt.content[seg_idx].type == 2) prefix += m.digits[m.FindDigit(curr_pt.content[seg_idx])].ordered_values[idx];
                    if (curr_pt.content[seg_idx].type == 3) prefix += m.symbols[m.FindSymbol(curr_pt.content[seg_idx])].ordered_values[idx];
                    seg_idx += 1;
                    if (seg_idx == curr_pt.content.size() - 1) break;
                }
            }

            // 统一的尾部 Segment 获取
            segment *a;
            int last_idx = curr_pt.content.size() - 1;
            if (curr_pt.content[last_idx].type == 1) a = &m.letters[m.FindLetter(curr_pt.content[last_idx])];
            if (curr_pt.content[last_idx].type == 2) a = &m.digits[m.FindDigit(curr_pt.content[last_idx])];
            if (curr_pt.content[last_idx].type == 3) a = &m.symbols[m.FindSymbol(curr_pt.content[last_idx])];

            // 核心拼接与 NEON 发射
            for (int i = 0; i < items; i++) {
                string guess = prefix + a->ordered_values[i];
                guesses[curr_base + i] = guess; 
                local_buf[cnt++] = guess;
                if (cnt == 4) { MD5Hash_NEON(local_buf, local_states); cnt = 0; }
            }
            if (cnt > 0) {
                while (cnt < 4) { local_buf[cnt++] = ""; }
                MD5Hash_NEON(local_buf, local_states);
            }
        } // 隐式 Barrier，所有线程在此自动汇合

        // 清空池子，准备接客下一波
        pt_pool.clear();
        base_idx_pool.clear();
        current_pool_items = 0;
    }
}