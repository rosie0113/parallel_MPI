#include "PCFG.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include "md5.h"
#include <iomanip>
#include <unordered_set>
#include <mpi.h>
#include <iostream>
#include <algorithm> 

using namespace std;
using namespace chrono;

int mpi_rank, mpi_size;

bool ComparePTProbMain(const PT& a, const PT& b) {
    return a.prob < b.prob;
}

int main(int argc, char* argv[])
{
    // 1. MPI 初始化
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    if (mpi_size < 2) {
        if (mpi_rank == 0) cout << "Error: Master-Worker 架构必须至少使用 2 个进程！" << endl;
        MPI_Finalize(); return 1;
    }

    // 2. MD5 引擎压测 
    if (mpi_rank == 0) cout << "Testing MD5Hash correctness..." << endl;
    string test_pws[8] = {"123456", "password", "12345678", "qwerty", "123456789", "12345", "1234", "111111"};
    string test_hashes[8] = {
        "e10adc3949ba59abbe56e057f20f883e", "5f4dcc3b5aa765d61d8327deb882cf99",
        "25d55ad283aa400af464c76d713c07ad", "d8578edf8458ce06fbc5bb76a58c5ca4",
        "25f9e794323b453885f5181f1b624d0b", "827ccb0eea8a706c4c34a16891f84e7b",
        "81dc9bdb52d04dc20036dbd8313ed055", "96e79218965eb72c92a549dd5a330112"
    };
    if (mpi_rank == 0) {
        for (int i = 0; i < 8; i += 4) {
            bit32 batch_states[4][4];   
            MD5Hash_NEON(&test_pws[i], batch_states);
            for (int k = 0; k < 4; k++) {
                stringstream ss;
                for (int i1 = 0; i1 < 4; i1 += 1) ss << std::setw(8) << std::setfill('0') << hex << batch_states[k][i1];
                if (ss.str() != test_hashes[i + k]) return 1; 
            }
        }
        cout << "MD5Hash test passed!" << endl;
    }

    // 3. 模型并行训练与内存流分发
    PriorityQueue q;
    auto start_train = system_clock::now();

    if (mpi_rank == 0) {
        q.m.train("/guessdata/Rockyou-singleLined-full.txt");
        q.m.order();
        q.m.store("pcfg_model.dat"); 
    }
    
    MPI_Barrier(MPI_COMM_WORLD);

    int file_size = 0;
    char* buffer = nullptr;

    if (mpi_rank == 0) {
        ifstream in("pcfg_model.dat", ios::binary | ios::ate);
        file_size = in.tellg();
        in.seekg(0, ios::beg);
        buffer = new char[file_size];
        in.read(buffer, file_size);
        in.close();
    }

    MPI_Bcast(&file_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (mpi_rank != 0) {
        buffer = new char[file_size]; 
    }

    MPI_Bcast(buffer, file_size, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (mpi_rank != 0) {
        string local_filename = "pcfg_model_worker_" + to_string(mpi_rank) + ".dat";
        ofstream out(local_filename, ios::binary);
        out.write(buffer, file_size);
        out.close();
        q.m.load(local_filename);
    }

    delete[] buffer; 

    auto end_train = system_clock::now();
    double time_train = duration_cast<microseconds>(end_train - start_train).count() / 1e6;

    vector<std::string> test_set;
    if (mpi_rank != 0) {
        ifstream test_data("/guessdata/Rockyou-singleLined-full.txt");
        int test_count = 0; string pw;
        while(test_data >> pw) {   
            test_count += 1; 
            test_set.push_back(pw);
            if (test_count >= 1000000) break;
        }
        // 对数组进行排序，为后面的二分查找做准备
        std::sort(test_set.begin(), test_set.end());
    }

    q.init();

    // =====================================================================
    // 异步调度核心分离
    // =====================================================================
    if (mpi_rank == 0) 
    {
        // ----------------------- [MASTER 核心区] -----------------------
        int active_workers = mpi_size - 1;
        int global_guesses = 0;
        int total_cracked = 0;
        
        cout << "Master-Worker Protocol Started with " << active_workers << " Workers." << endl;
        auto start_guess = system_clock::now();

        while (active_workers > 0) 
        {
            int result[2]; 
            MPI_Status status;
            MPI_Recv(result, 2, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
            
            global_guesses += result[0];
            total_cracked += result[1];

            if (global_guesses >= 10000000 || q.priority.empty()) {
                int task_data[256];
                task_data[0] = -1; 
                MPI_Send(task_data, 256, MPI_INT, status.MPI_SOURCE, 1, MPI_COMM_WORLD);
                active_workers--;
                continue;
            }

            std::pop_heap(q.priority.begin(), q.priority.end(), ComparePTProbMain);
            PT current_pt = q.priority.back();
            q.priority.pop_back();

            vector<PT> new_pts = current_pt.NewPTs();
            for (PT pt : new_pts) {
                q.CalProb(pt);
                q.priority.push_back(pt);
                std::push_heap(q.priority.begin(), q.priority.end(), ComparePTProbMain);
            }

            int pt_index = -1;
            for (int i = 0; i < q.m.ordered_pts.size(); i++) {
                if (q.m.ordered_pts[i].content.size() == current_pt.content.size()) {
                    bool match = true;
                    for (int j = 0; j < current_pt.content.size(); j++) {
                        if (q.m.ordered_pts[i].content[j].type != current_pt.content[j].type ||
                            q.m.ordered_pts[i].content[j].length != current_pt.content[j].length) {
                            match = false; break;
                        }
                    }
                    if (match) { pt_index = i; break; }
                }
            }

            int task_data[256];
            task_data[0] = pt_index;
            task_data[1] = current_pt.content.size();
            for (int j = 0; j < task_data[1]; j++) task_data[2+j] = current_pt.curr_indices[j];

            MPI_Send(task_data, 256, MPI_INT, status.MPI_SOURCE, 1, MPI_COMM_WORLD);
        }

        auto end_guess = system_clock::now();
        double time_total_wall = duration_cast<microseconds>(end_guess - start_guess).count() / 1e6;

        // 接收打工人的最后汇报，并回收他们下班前“尾巴缓冲池”里的破解数
        double max_guess_time = 0;
        double max_hash_time = 0;
        for (int i = 1; i < mpi_size; i++) {
            double final_data[3];
            MPI_Status status;
            // 接收 tag 2 的最终数据包: {guess_time, hash_time, tail_cracked}
            MPI_Recv(final_data, 3, MPI_DOUBLE, i, 2, MPI_COMM_WORLD, &status);
            if (final_data[0] > max_guess_time) max_guess_time = final_data[0];
            if (final_data[1] > max_hash_time) max_hash_time = final_data[1];
            total_cracked += (int)final_data[2]; // 加上尾巴漏掉的命中数
        }

        cout << "\n=== Distributed Guessing Complete ===" << endl;
        cout << "Guesses generated: " << global_guesses << endl;
        cout << "Worker Guess Time (Critical Path): " << max_guess_time << " seconds" << endl;
        cout << "Worker Hash Time (Critical Path): " << max_hash_time << " seconds" << endl;
        cout << "Total Wall-clock Time: " << time_total_wall << " seconds" << endl;
        cout << "Total Cracked: " << total_cracked << endl;
        cout << "Train Time: " << time_train << " seconds" << endl;
    } 
    else 
    {
        // ----------------------- [WORKER 核心区] -----------------------
        int local_generated = 0;
        int local_cracked = 0;
        double local_time_guess = 0;
        double local_time_hash = 0;

        while (true) 
        {
            int result[2] = {local_generated, local_cracked};
            MPI_Send(result, 2, MPI_INT, 0, 0, MPI_COMM_WORLD);

            local_generated = 0;
            local_cracked = 0;

            int task_data[256];
            MPI_Status status;
            MPI_Recv(task_data, 256, MPI_INT, 0, 1, MPI_COMM_WORLD, &status);

            // 收到下班通知直接退出，因为我们后面的流水线保证了每批数据都被干净地处理完了，没有尾巴
            if (task_data[0] == -1) break; 

            int pt_index = task_data[0];
            PT pt = q.m.ordered_pts[pt_index];
            int len = task_data[1];
            pt.curr_indices.clear();
            for (int j = 0; j < len; j++) pt.curr_indices.push_back(task_data[2+j]);

            pt.max_indices.clear();
            for (segment seg : pt.content) {
                if (seg.type == 1) pt.max_indices.push_back(q.m.letters[q.m.FindLetter(seg)].ordered_values.size());
                if (seg.type == 2) pt.max_indices.push_back(q.m.digits[q.m.FindDigit(seg)].ordered_values.size());
                if (seg.type == 3) pt.max_indices.push_back(q.m.symbols[q.m.FindSymbol(seg)].ordered_values.size());
            }

            int total_items = 0;
            if (pt.content.size() == 1) total_items = pt.max_indices[0];
            else total_items = pt.max_indices[pt.content.size() - 1];

            if (total_items > 0) {
                // 1. 提取前缀
                string prefix = "";
                if (pt.content.size() > 1) {
                    int seg_idx = 0;
                    for (int idx : pt.curr_indices) {
                        if (pt.content[seg_idx].type == 1) prefix += q.m.letters[q.m.FindLetter(pt.content[seg_idx])].ordered_values[idx];
                        if (pt.content[seg_idx].type == 2) prefix += q.m.digits[q.m.FindDigit(pt.content[seg_idx])].ordered_values[idx];
                        if (pt.content[seg_idx].type == 3) prefix += q.m.symbols[q.m.FindSymbol(pt.content[seg_idx])].ordered_values[idx];
                        seg_idx += 1;
                        if (seg_idx == pt.content.size() - 1) break;
                    }
                }

                segment *a;
                int last_idx = pt.content.size() - 1;
                if (pt.content[last_idx].type == 1) a = &q.m.letters[q.m.FindLetter(pt.content[last_idx])];
                if (pt.content[last_idx].type == 2) a = &q.m.digits[q.m.FindDigit(pt.content[last_idx])];
                if (pt.content[last_idx].type == 3) a = &q.m.symbols[q.m.FindSymbol(pt.content[last_idx])];

                
                // 废弃 q.Generate，改为每次最多生成 10 万条，处理完立刻物理释放内存！
                auto start_gen = system_clock::now();
                int current_idx = 0;
                
                while (current_idx < total_items) {
                    // 每次循环最多只吃 100,000 个口令
                    int batch_end = std::min(current_idx + 100000, total_items);
                    
                    // 局部数组：利用 C++ 作用域特性，一旦跑完单次 while 循环，立刻自动被系统销毁回收！
                    vector<string> local_guesses;
                    local_guesses.reserve(batch_end - current_idx + 4); 

                    // 只生成当前这一小块的数据
                    for (int i = current_idx; i < batch_end; i++) {
                        local_guesses.push_back(prefix + a->ordered_values[i]);
                    }
                    
                    local_generated += local_guesses.size();
                    current_idx = batch_end;

                    auto end_gen = system_clock::now();
                    local_time_guess += duration_cast<microseconds>(end_gen - start_gen).count() / 1e6;

                    // 补齐 4 的倍数，满足 NEON 胃口
                    while (local_guesses.size() % 4 != 0) local_guesses.push_back("");
                    int local_total_guesses = local_guesses.size();
                    
                    // 撞库
                    for (int i = 0; i < local_total_guesses; i++) {
                        if (local_guesses[i] != "" && std::binary_search(test_set.begin(), test_set.end(), local_guesses[i])) {
                            local_cracked++;
                        }
                    }

                    // 哈希
                    auto start_hash = system_clock::now();
                    for (int i = 0; i < local_total_guesses; i += 4) {
                        bit32 batch_states[4][4];  
                        MD5Hash_NEON(&local_guesses[i], batch_states);
                    }
                    auto end_hash = system_clock::now();
                    local_time_hash += duration_cast<microseconds>(end_hash - start_hash).count() / 1e6;
                    
                    // 为下一块重置计时
                    start_gen = system_clock::now();
                } // 只要走到这行，local_guesses 占用的内存直接清空。下一个循环重新分配
            }
        }

        // 下班前汇报 (tag = 2)
        double final_data[3] = {local_time_guess, local_time_hash, (double)local_cracked};
        MPI_Send(final_data, 3, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
    }
    
    MPI_Finalize();
    return 0;
}