#include "PCFG.h"
#include <chrono>
#include <fstream>
#include "md5.h"
#include <iomanip>
#include <unordered_set>
#include <mpi.h>
#include <iostream>

using namespace std;
using namespace chrono;

// 定义全局的 MPI 参数，供 guessing.cpp 和 train.cpp 引用
int mpi_rank, mpi_size;

int main(int argc, char* argv[])
{
    // ==========================================================
    // 1. MPI 初始化与通信域分裂 
    // ==========================================================
    MPI_Init(&argc, &argv);

    // 获取系统真实分配的总进程数 (比如 qsub 申请 1 节点，这里默认是 8)
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // 【动态调整靶向进程数】
    int TARGET_PROCESSES = 4; 

    // 防止设置的进程数超过了系统实际分配的进程数
    if (TARGET_PROCESSES > world_size) TARGET_PROCESSES = world_size;

    // 创建一个新的通信域 active_comm
    MPI_Comm active_comm;
    // rank 小于 TARGET 的进入同一组 (color = 0)，其他的为 MPI_UNDEFINED (被抛弃)
    int color = (world_rank < TARGET_PROCESSES) ? 0 : MPI_UNDEFINED;
    
    // 执行通信域分裂
    MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &active_comm);

    // 对于被抛弃的多余进程，直接让它们结束下班
    if (active_comm == MPI_COMM_NULL) {
        MPI_Finalize();
        return 0; 
    }

    // 更新当前进程在全新通信域中的 rank 和 size
    MPI_Comm_rank(active_comm, &mpi_rank);
    MPI_Comm_size(active_comm, &mpi_size);

    // ==========================================================
    // 2. 基础数据准备
    // ==========================================================
    double time_hash = 0;  
    double time_guess = 0; 
    double time_train = 0; 
    PriorityQueue q;
    
    
    auto start_train = system_clock::now();
    q.m.train("/guessdata/Rockyou-singleLined-full.txt");
    q.m.order();
    auto end_train = system_clock::now();
    auto duration_train = duration_cast<microseconds>(end_train - start_train);
    time_train = double(duration_train.count()) * microseconds::period::num / microseconds::period::den;

    // 加载测试数据用于验证破解率
    unordered_set<std::string> test_set;
    ifstream test_data("/guessdata/Rockyou-singleLined-full.txt");
    int test_count = 0;
    string pw;
    while(test_data >> pw) {   
        test_count += 1;
        test_set.insert(pw);
        if (test_count >= 1000000) break;
    }
    
    int local_cracked = 0; // 本地 cracked 计数

    q.init();
    if (mpi_rank == 0) cout << "here" << endl;
    
    int global_curr_num = 0; 
    auto start = system_clock::now();
    int history = 0; 

    // ==========================================================
    // 3. 核心循环
    // ==========================================================
    while (!q.priority.empty())
    {
        q.PopNext(); 
        
        // 收集全局已生成的猜测数量 
        int local_guesses = q.guesses.size();
        int global_guesses = 0;
        MPI_Allreduce(&local_guesses, &global_guesses, 1, MPI_INT, MPI_SUM, active_comm);

        if (global_guesses - global_curr_num >= 100000)
        {
            if (mpi_rank == 0) cout << "Guesses generated: " << history + global_guesses << endl;
            global_curr_num = global_guesses;

            int should_exit = 0;
            if (history + global_guesses > 10000000) {
                should_exit = 1; 
            }
            
            // 广播退出信号 
            MPI_Bcast(&should_exit, 1, MPI_INT, 0, active_comm);

            if (should_exit)
            {
                auto end = system_clock::now();
                auto duration = duration_cast<microseconds>(end - start);
                time_guess = double(duration.count()) * microseconds::period::num / microseconds::period::den;
                
                // 规约合并破解成功的总数
                int total_cracked = 0;
                MPI_Reduce(&local_cracked, &total_cracked, 1, MPI_INT, MPI_SUM, 0, active_comm);

                if (mpi_rank == 0) {
                    cout << "Guess time:" << time_guess - time_hash << " seconds" << endl;
                    cout << "Hash time:" << time_hash << " seconds" << endl;
                    cout << "Train time:" << time_train << " seconds" << endl;
                    cout << "Cracked:" << total_cracked << endl; 
                }
                break;
            }
        }

        // 达到百万阈值，触发哈希
        if (global_curr_num > 1000000)
        {
            auto start_hash = system_clock::now();
            
            // 预处理，为了避免 NEON 引擎越界，提前用空字符串把 vector 补齐到 4 的整数倍
            while (q.guesses.size() % 4 != 0) {
                q.guesses.push_back("");
            }
            
            int local_total_guesses = q.guesses.size(); 
            for (int i = 0; i < local_total_guesses; i += 4)
            {
                // 先比对当前 4 个口令是否撞库成功
                for (int k = 0; k < 4; k++) {
                    if (q.guesses[i+k] != "" && test_set.find(q.guesses[i+k]) != test_set.end()) {
                        local_cracked++;
                    }
                }

                bit32 batch_states[4][4];  
                // 执行 SIMD 批量哈希
                MD5Hash_NEON(&q.guesses[i], batch_states);
            }

            auto end_hash = system_clock::now();
            auto duration = duration_cast<microseconds>(end_hash - start_hash);
            time_hash += double(duration.count()) * microseconds::period::num / microseconds::period::den;

            history += global_curr_num;
            global_curr_num = 0;
            q.guesses.clear();
        }
    }
    
    // 销毁 MPI 环境
    MPI_Finalize();
    return 0;
}