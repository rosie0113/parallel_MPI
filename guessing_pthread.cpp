#include "PCFG.h"
#include <pthread.h>
#include <cstdint>         
#include <algorithm> // 必须引入：用于建堆 O(log N) 优化
#include <atomic>    // 必须引入：用于无锁动态任务窃取

using namespace std;
typedef uint32_t bit32;

// 声明 NEON 引擎
extern void MD5Hash_NEON(string inputs[4], bit32 states[4][4]);

const int NUM_TOTAL_THREADS = 8; 
const int NUM_WORKERS = NUM_TOTAL_THREADS - 1;

// ================= 全局任务聚合池与原子取号机 =================
static vector<PT> pt_pool;
static vector<int> base_idx_pool;
static int current_pool_items = 0;
static std::atomic<int> next_task_idx(0); // 原子取号机，极速无锁！

// 静态线程池同步屏障
static pthread_barrier_t start_barrier;
static pthread_barrier_t end_barrier;

// 改造共享任务黑板
struct SharedTask {
    vector<PT>* pool_ptr;       
    vector<int>* bases_ptr;     
    void* pq_ptr;               // 核心修复：把 PriorityQueue 的指针传给子线程！
    bool running;
} shared_task;

struct ThreadParam {
    int t_id;
};

static pthread_t workers[7];
static ThreadParam params[8]; 

// ================= 定义一个比较器，用于构建最大堆 =================
bool ComparePTProb(const PT& a, const PT& b) {
    return a.prob < b.prob;
}

// ================= Worker 线程死循环 (1-7号线程) =================
void* worker_thread_func(void* arg) {
    while (true) {
        pthread_barrier_wait(&start_barrier); // 等待发令枪
        if (!shared_task.running) break;      

        // 强转回 PriorityQueue 指针，彻底解决 m 和 guesses 找不到的问题！
        PriorityQueue* pq = (PriorityQueue*)shared_task.pq_ptr;

        // 动态任务窃取核心逻辑
        while (true) {
            // 原子取号，谁快谁拿
            int p = next_task_idx.fetch_add(1); 
            if (p >= shared_task.pool_ptr->size()) break; // 任务池空了，下班

            PT curr_pt = (*shared_task.pool_ptr)[p];
            int curr_base = (*shared_task.bases_ptr)[p];
            int items = (curr_pt.content.size() == 1) ? curr_pt.max_indices[0] : curr_pt.max_indices[curr_pt.content.size() - 1];

            alignas(64) string local_buf[4];
            bit32 local_states[4][4];
            int cnt = 0;

            string prefix = "";
            if (curr_pt.content.size() > 1) {
                int seg_idx = 0;
                for (int idx : curr_pt.curr_indices) {
                    if (curr_pt.content[seg_idx].type == 1) prefix += pq->m.letters[pq->m.FindLetter(curr_pt.content[seg_idx])].ordered_values[idx];
                    if (curr_pt.content[seg_idx].type == 2) prefix += pq->m.digits[pq->m.FindDigit(curr_pt.content[seg_idx])].ordered_values[idx];
                    if (curr_pt.content[seg_idx].type == 3) prefix += pq->m.symbols[pq->m.FindSymbol(curr_pt.content[seg_idx])].ordered_values[idx];
                    seg_idx += 1;
                    if (seg_idx == curr_pt.content.size() - 1) break;
                }
            }

            segment *a;
            int last_idx = curr_pt.content.size() - 1;
            if (curr_pt.content[last_idx].type == 1) a = &pq->m.letters[pq->m.FindLetter(curr_pt.content[last_idx])];
            if (curr_pt.content[last_idx].type == 2) a = &pq->m.digits[pq->m.FindDigit(curr_pt.content[last_idx])];
            if (curr_pt.content[last_idx].type == 3) a = &pq->m.symbols[pq->m.FindSymbol(curr_pt.content[last_idx])];

            for (int i = 0; i < items; i++) {
                string guess = prefix + a->ordered_values[i];
                pq->guesses[curr_base + i] = guess; 
                local_buf[cnt++] = guess;
                if (cnt == 4) { MD5Hash_NEON(local_buf, local_states); cnt = 0; }
            }
            if (cnt > 0) {
                while (cnt < 4) { local_buf[cnt++] = ""; }
                MD5Hash_NEON(local_buf, local_states);
            }
        } 
        pthread_barrier_wait(&end_barrier); 
    }
    return NULL;
}

void cleanup_workers() {
    if (shared_task.running) {
        shared_task.running = false;
        pthread_barrier_wait(&start_barrier); 
        for (int i = 0; i < NUM_WORKERS; i++) {
            pthread_join(workers[i], NULL);   
        }
    }
}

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
    static bool thread_pool_init = false;
    if (!thread_pool_init) {
        pthread_barrier_init(&start_barrier, NULL, NUM_TOTAL_THREADS);
        pthread_barrier_init(&end_barrier, NULL, NUM_TOTAL_THREADS);
        shared_task.running = true;
        
        // 核心：把 PriorityQueue 自己的指针存起来给线程用
        shared_task.pq_ptr = this; 
        
        for (int i = 1; i <= NUM_WORKERS; i++) {
            params[i].t_id = i;
            pthread_create(&workers[i-1], NULL, worker_thread_func, &params[i]);
        }
        atexit(cleanup_workers);
        thread_pool_init = true;
    }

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
    
    // 把乱序 vector 瞬间变为 O(log N) 的极速最大堆！
    std::make_heap(priority.begin(), priority.end(), ComparePTProb);
}

void PriorityQueue::PopNext()
{
    // O(log N) 弹出最强概率 PT
    std::pop_heap(priority.begin(), priority.end(), ComparePTProb);
    PT current_pt = priority.back();
    priority.pop_back(); 

    Generate(current_pt);

    vector<PT> new_pts = current_pt.NewPTs();
    for (PT pt : new_pts)
    {
        CalProb(pt);
        priority.push_back(pt);
        // O(log N) 插入新 PT
        std::push_heap(priority.begin(), priority.end(), ComparePTProb);
    }
}

vector<PT> PT::NewPTs()
{
    vector<PT> res;
    if (content.size() == 1) return res;
    else {
        int init_pivot = pivot;
        for (int i = pivot; i < curr_indices.size() - 1; i += 1) {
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
    int total_items = 0;
    if (pt.content.size() == 1) total_items = pt.max_indices[0];
    else total_items = pt.max_indices[pt.content.size() - 1];

    int base_idx = guesses.size();
    guesses.resize(guesses.size() + total_items);
    total_guesses += total_items;

    // 所有任务无脑入池
    pt_pool.push_back(pt);
    base_idx_pool.push_back(base_idx);
    current_pool_items += total_items;

    // 攒够 1000000 个任务，打响发令枪！
    if (current_pool_items >= 1000000) {
        shared_task.pool_ptr = &pt_pool;
        shared_task.bases_ptr = &base_idx_pool;
        shared_task.pq_ptr = this; 
        
        next_task_idx.store(0); // 取号机清零
        pthread_barrier_wait(&start_barrier); // 唤醒 7 个子线程

        // ==========================================
        // 第 8 个线程（主线程）也亲自下场抢活！
        // ==========================================
        while (true) {
            int p = next_task_idx.fetch_add(1); 
            if (p >= shared_task.pool_ptr->size()) break; 

            PT curr_pt = (*shared_task.pool_ptr)[p];
            int curr_base = (*shared_task.bases_ptr)[p];
            int items = (curr_pt.content.size() == 1) ? curr_pt.max_indices[0] : curr_pt.max_indices[curr_pt.content.size() - 1];

            alignas(64) string local_buf[4];
            bit32 local_states[4][4];
            int cnt = 0;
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

            segment *a;
            int last_idx = curr_pt.content.size() - 1;
            if (curr_pt.content[last_idx].type == 1) a = &m.letters[m.FindLetter(curr_pt.content[last_idx])];
            if (curr_pt.content[last_idx].type == 2) a = &m.digits[m.FindDigit(curr_pt.content[last_idx])];
            if (curr_pt.content[last_idx].type == 3) a = &m.symbols[m.FindSymbol(curr_pt.content[last_idx])];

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
        } 

        // 主线程干完活，等待子线程收包
        pthread_barrier_wait(&end_barrier);

        // 卸磨杀驴，清空池子准备接客下一波
        pt_pool.clear();
        base_idx_pool.clear();
        current_pool_items = 0;
    }
}