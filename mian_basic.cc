#include "PCFG.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include "md5.h"
#include <iomanip>
#include <cstdlib>
#include <mpi.h>
#include <iostream>

using namespace std;
using namespace chrono;

int mpi_rank, mpi_size;

int main(int argc, char* argv[])
{
    // ==========================================================
    // 1. MPI 初始化
    // ==========================================================
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    // ==========================================================
    // 2. MD5 引擎正确性压测
    // ==========================================================
    if (mpi_rank == 0) cout << "Testing MD5Hash correctness..." << endl;
    string test_pws[8] = {"123456", "password", "12345678", "qwerty", "123456789", "12345", "1234", "111111"};
    string test_hashes[8] = {
        "e10adc3949ba59abbe56e057f20f883e",
        "5f4dcc3b5aa765d61d8327deb882cf99",
        "25d55ad283aa400af464c76d713c07ad",
        "d8578edf8458ce06fbc5bb76a58c5ca4",
        "25f9e794323b453885f5181f1b624d0b",
        "827ccb0eea8a706c4c34a16891f84e7b",
        "81dc9bdb52d04dc20036dbd8313ed055",
        "96e79218965eb72c92a549dd5a330112"
    };

    for (int i = 0; i < 8; i += 4) {
        bit32 batch_states[4][4];   
        MD5Hash_NEON(&test_pws[i], batch_states);

        for (int k = 0; k < 4; k++) {
            stringstream ss;
            for (int i1 = 0; i1 < 4; i1 += 1) {
                ss << std::setw(8) << std::setfill('0') << hex << batch_states[k][i1];
            }
            if (ss.str() != test_hashes[i + k]) {
                cout << "MD5Hash_NEON test failed for " << test_pws[i + k] << "!" << endl;
                cout << "Expected: " << test_hashes[i + k] << "\nGot:      " << ss.str() << endl;
                return 1;
            }
        }
    }
    if (mpi_rank == 0) {
      cout << "MD5Hash_NEON 结果完全正确！" << endl;
      cout << "MD5Hash test passed!" << endl; 
    }

    double time_hash = 0;  
    double time_guess = 0; 
    double time_train = 0; 
    PriorityQueue q;

    auto start_train = system_clock::now();
    if (mpi_rank == 0) {
        q.m.train("/guessdata/Rockyou-singleLined-full.txt");
        q.m.order();
        q.m.store("pcfg_model.dat");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (mpi_rank != 0) {
        q.m.load("pcfg_model.dat");
    }
    auto end_train = system_clock::now();
    auto duration_train = duration_cast<microseconds>(end_train - start_train);
    time_train = double(duration_train.count()) * microseconds::period::num / microseconds::period::den;

    q.init();
    if (mpi_rank == 0) cout << "here" << endl;
    
    int global_curr_num = 0;
    auto start = system_clock::now();
    int history = 0;
    
    // ==========================================================
    // 3. 核心生成与哈希碰撞循环
    // ==========================================================
    while (!q.priority.empty())
    {
        q.PopNext();
        
        int local_guesses = q.guesses.size();
        int global_guesses = 0;
        MPI_Allreduce(&local_guesses, &global_guesses, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (global_guesses - global_curr_num >= 100000)
        {
            if (mpi_rank == 0) cout << "Guesses generated: " << history + global_guesses << endl;
            global_curr_num = global_guesses;
            
            int should_exit = 0;
            if (history + global_guesses > 10000000) {
                should_exit = 1;
            }
            
            MPI_Bcast(&should_exit, 1, MPI_INT, 0, MPI_COMM_WORLD);

            if (should_exit) {
                auto end = system_clock::now();
                auto duration = duration_cast<microseconds>(end - start);
                time_guess = double(duration.count()) * microseconds::period::num / microseconds::period::den;

                if (mpi_rank == 0) {
                    cout << "Guess time:" << time_guess - time_hash << " seconds"<< endl;
                    cout << "Hash time:" << time_hash << " seconds"<<endl;
                    cout << "Train time:" << time_train <<" seconds"<<endl;
                }
                break;
            }
        }

        if (global_curr_num >= 1000000)
        {
            auto start_hash = system_clock::now();
            
            while (q.guesses.size() % 4 != 0) q.guesses.push_back("");
            
            int local_total_guesses = q.guesses.size(); 
            for (int i = 0; i < local_total_guesses; i += 4)
            {
                bit32 batch_states[4][4];  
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
    MPI_Finalize();
    return 0; 
}