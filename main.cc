#include "PCFG.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include "md5.h"
#include <iomanip>
#include <vector>
#include <algorithm>
#include <mpi.h>
#include <iostream>
#include <cstring>
#include <omp.h> 

using namespace std;
using namespace chrono;

int mpi_rank, mpi_size;

bool ComparePTProbMain(const PT& a, const PT& b) {
    return a.prob < b.prob;
}

int main(int argc, char* argv[])
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    if (mpi_size < 2) {
        if (mpi_rank == 0) cout << "错误：生产者-消费者流水线架构至少需要 2 个进程" << endl;
        MPI_Finalize(); return 1;
    }

    PriorityQueue q;
    double time_train = 0;

    if (mpi_rank == 0) {
        auto start_train = system_clock::now();
        omp_set_num_threads(2); 
        q.m.train("/guessdata/Rockyou-singleLined-full.txt");
        q.m.order();
        q.init();
        auto end_train = system_clock::now();
        time_train = duration_cast<microseconds>(end_train - start_train).count() / 1e6;
    }

    vector<std::string> test_set;
    if (mpi_rank != 0) {
        ifstream test_data("/guessdata/Rockyou-singleLined-full.txt");
        int test_count = 0; string pw;
        while(test_data >> pw) {   
            test_count += 1; test_set.push_back(pw);
            if (test_count >= 1000000) break;
        }
        std::sort(test_set.begin(), test_set.end()); 
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) 
    {
        // ----------------------- [生成端 (生产者)] -----------------------
        cout << "Producer-Consumer Pipeline Started. 1 Generator -> " << mpi_size - 1 << " Hashers." << endl;
        
        int global_guesses = 0;
        auto start_guess = system_clock::now();
        
        // 生产者的专属秒表
        double local_time_guess = 0;

        char send_buffers[2][100000][32]; 
        MPI_Request reqs[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
        int active_buf = 0;

        while (global_guesses < 10000000 && !q.priority.empty()) 
        {
            std::pop_heap(q.priority.begin(), q.priority.end(), ComparePTProbMain);
            PT current_pt = q.priority.back();
            q.priority.pop_back();

            vector<PT> new_pts = current_pt.NewPTs();
            for (PT pt : new_pts) {
                q.CalProb(pt);
                q.priority.push_back(pt);
                std::push_heap(q.priority.begin(), q.priority.end(), ComparePTProbMain);
            }

            int total_items = 0;
            if (current_pt.content.size() == 1) total_items = current_pt.max_indices[0];
            else total_items = current_pt.max_indices[current_pt.content.size() - 1];

            if (total_items <= 0) continue;

            string prefix = "";
            if (current_pt.content.size() > 1) {
                int seg_idx = 0;
                for (int idx : current_pt.curr_indices) {
                    if (current_pt.content[seg_idx].type == 1) prefix += q.m.letters[q.m.FindLetter(current_pt.content[seg_idx])].ordered_values[idx];
                    if (current_pt.content[seg_idx].type == 2) prefix += q.m.digits[q.m.FindDigit(current_pt.content[seg_idx])].ordered_values[idx];
                    if (current_pt.content[seg_idx].type == 3) prefix += q.m.symbols[q.m.FindSymbol(current_pt.content[seg_idx])].ordered_values[idx];
                    seg_idx += 1;
                    if (seg_idx == current_pt.content.size() - 1) break;
                }
            }

            segment *a;
            int last_idx = current_pt.content.size() - 1;
            if (current_pt.content[last_idx].type == 1) a = &q.m.letters[q.m.FindLetter(current_pt.content[last_idx])];
            if (current_pt.content[last_idx].type == 2) a = &q.m.digits[q.m.FindDigit(current_pt.content[last_idx])];
            if (current_pt.content[last_idx].type == 3) a = &q.m.symbols[q.m.FindSymbol(current_pt.content[last_idx])];

            int current_idx = 0;
            while (current_idx < total_items && global_guesses < 10000000) 
            {
                int batch_size = std::min(total_items - current_idx, 100000);

                MPI_Wait(&reqs[active_buf], MPI_STATUS_IGNORE);

                // 只计算真正的 CPU 生成拼接耗时，不计入网络等待
                auto start_gen = system_clock::now();
                #pragma omp parallel for num_threads(3)
                for (int i = 0; i < batch_size; i++) {
                    string pw = prefix + a->ordered_values[current_idx + i];
                    strncpy(send_buffers[active_buf][i], pw.c_str(), 31);
                    send_buffers[active_buf][i][31] = '\0';
                }
                auto end_gen = system_clock::now();
                local_time_guess += duration_cast<microseconds>(end_gen - start_gen).count() / 1e6;

                int idle_hasher;
                MPI_Recv(&idle_hasher, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Isend(send_buffers[active_buf], batch_size * 32, MPI_CHAR, idle_hasher, 1, MPI_COMM_WORLD, &reqs[active_buf]);

                global_guesses += batch_size;
                current_idx += batch_size;
                active_buf = 1 - active_buf; 
            }
        }

        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE); 

        for (int i = 1; i < mpi_size; i++) {
            int idle_hasher;
            MPI_Recv(&idle_hasher, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            int dummy = -1;
            MPI_Send(&dummy, 1, MPI_INT, idle_hasher, 99, MPI_COMM_WORLD); 
        }

        int total_cracked = 0;
        double max_hash_time = 0;
        for (int i = 1; i < mpi_size; i++) {
            double final_data[2]; // [0] 是破解数, [1] 是该进程的哈希时间
            MPI_Recv(final_data, 2, MPI_DOUBLE, i, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            total_cracked += (int)final_data[0];
            if (final_data[1] > max_hash_time) max_hash_time = final_data[1];
        }

        auto end_guess = system_clock::now();
        double time_total_wall = duration_cast<microseconds>(end_guess - start_guess).count() / 1e6;

        cout << "\n=== Pipeline Distributed Guessing Complete ===" << endl;
        cout << "Guesses generated: " << global_guesses << endl;
        cout << "Producer Guess Time (Rank 0): " << local_time_guess << " seconds" << endl;
        cout << "Consumer Hash Time (Max Critical Path): " << max_hash_time << " seconds" << endl;
        cout << "Total Wall-clock Time: " << time_total_wall << " seconds" << endl;
        cout << "Total Cracked: " << total_cracked << endl;
        cout << "Train Time: " << time_train << " seconds" << endl;
    } 
    else 
    {
        // ----------------------- [加密端 (消费者)] -----------------------
        char recv_buffer[100000][32];
        int local_cracked = 0;
        // 消费者的专属秒表
        double local_time_hash = 0;

        while (true) 
        {
            int my_rank = mpi_rank;
            MPI_Send(&my_rank, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);

            MPI_Status status;
            MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &status); 

            if (status.MPI_TAG == 99) {
                int dummy;
                MPI_Recv(&dummy, 1, MPI_INT, 0, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                break; 
            }

            int count;
            MPI_Get_count(&status, MPI_CHAR, &count); 
            MPI_Recv(recv_buffer, count, MPI_CHAR, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
            int batch_size = count / 32;

            // 只计算纯粹的 CPU 碰撞耗时，不计入阻塞等待
            auto start_hash = system_clock::now();
            #pragma omp parallel for num_threads(4) reduction(+:local_cracked)
            for (int i = 0; i < batch_size; i += 4) 
            {
                string inputs[4];
                for (int k = 0; k < 4; k++) {
                    if (i + k < batch_size) inputs[k] = recv_buffer[i + k];
                    else inputs[k] = ""; 
                }

                bit32 batch_states[4][4];  
                MD5Hash_NEON(inputs, batch_states);

                for (int k = 0; k < 4; k++) {
                    if (inputs[k] != "" && std::binary_search(test_set.begin(), test_set.end(), inputs[k])) {
                        local_cracked++;
                    }
                }
            }
            auto end_hash = system_clock::now();
            local_time_hash += duration_cast<microseconds>(end_hash - start_hash).count() / 1e6;
        }

        // 下班前汇报：将破解数和自己的秒表时间打包发给老板
        double final_data[2] = {(double)local_cracked, local_time_hash};
        MPI_Send(final_data, 2, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
    }
    
    MPI_Finalize();
    return 0;
}