#include "PCFG.h"
#include <fstream>
#include <cctype>
#include <algorithm>
#include <omp.h>           // 引入 OpenMP
#include <unordered_map>   // 引入 O(1) 的哈希表
#include <vector>

// ====================================================================================
// 终极优化版 PCFG 并行训练引擎 (Map-Reduce 架构)
// ====================================================================================

void model::train(string path)
{
    // ---------------------------------------------------------
    // 阶段一：I/O 剥离，一次性全量加载数据到内存
    // ---------------------------------------------------------
    cout << "Training..." << endl;
    cout << "Training phase 1: Reading passwords into memory..." << endl;
    
    vector<string> passwords;
    string pw;
    ifstream train_set(path);
    int lines = 0;
    while (train_set >> pw)
    {
        passwords.push_back(pw);
        lines += 1;
        if (lines % 1000000 == 0) {
            cout << "Lines read: " << lines << endl;
        }
        if (lines > 3000000) break; // 保持原有的 300 万读取上限
    }
    cout << "Total passwords loaded: " << passwords.size() << endl;

    // ---------------------------------------------------------
    // 阶段二：Map - 线程局部无锁解析与统计 (O(1) 哈希表)
    // ---------------------------------------------------------
    cout << "Training phase 2: Map-Reduce parallel parsing..." << endl;

    int num_threads = omp_get_max_threads();
    
    // 为每个线程分配私有账本（避免一切锁竞争）
    // 结构: vector 的索引对应线程 ID
    vector<unordered_map<string, int>> global_pt_maps(num_threads);
    vector<unordered_map<int, unordered_map<string, int>>> global_L_maps(num_threads);
    vector<unordered_map<int, unordered_map<string, int>>> global_D_maps(num_threads);
    vector<unordered_map<int, unordered_map<string, int>>> global_S_maps(num_threads);
    vector<int> global_total_preterms(num_threads, 0);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        // 获取当前线程的私有账本引用
        auto& local_pt = global_pt_maps[tid];
        auto& local_L = global_L_maps[tid];
        auto& local_D = global_D_maps[tid];
        auto& local_S = global_S_maps[tid];
        int& local_total = global_total_preterms[tid];

        // 静态均分 300 万条密码给所有线程
        #pragma omp for schedule(static)
        for (size_t i = 0; i < passwords.size(); i++) 
        {
            string p = passwords[i];
            string pt_str = "";       // 用字符串拼接表示 PT 结构，如 "L6_D2_S1_"
            string curr_part = "";
            int curr_type = 0;        // 0: 未设置, 1: 字母, 2: 数字, 3: 特殊字符

            for (char ch : p) 
            {
                int type = 0;
                if (isalpha(ch)) type = 1;
                else if (isdigit(ch)) type = 2;
                else type = 3;

                // 遇到类型切换，结算上一个 segment
                if (curr_type != 0 && type != curr_type) 
                {
                    int len = curr_part.length();
                    if (curr_type == 1) { local_L[len][curr_part]++; pt_str += "L" + to_string(len) + "_"; }
                    else if (curr_type == 2) { local_D[len][curr_part]++; pt_str += "D" + to_string(len) + "_"; }
                    else if (curr_type == 3) { local_S[len][curr_part]++; pt_str += "S" + to_string(len) + "_"; }
                    curr_part = "";
                }
                curr_type = type;
                curr_part += ch;
            }
            // 结算最后一个 segment
            if (!curr_part.empty()) 
            {
                int len = curr_part.length();
                if (curr_type == 1) { local_L[len][curr_part]++; pt_str += "L" + to_string(len) + "_"; }
                else if (curr_type == 2) { local_D[len][curr_part]++; pt_str += "D" + to_string(len) + "_"; }
                else if (curr_type == 3) { local_S[len][curr_part]++; pt_str += "S" + to_string(len) + "_"; }
            }
            
            // 统计该 PT 出现的频次
            local_pt[pt_str]++;
            local_total++;
        }
    } // 隐式 Barrier，所有线程并行统计完毕

    // ---------------------------------------------------------
    // 阶段三：Reduce - 汇总私有账本至全局模型
    // ---------------------------------------------------------
    cout << "Training phase 3: Merging parallel results into global model..." << endl;
    
    // 主控汇总表
    unordered_map<int, unordered_map<string, int>> master_L, master_D, master_S;
    unordered_map<string, int> master_PT;

    // 1. 合并所有线程的私有账本
    for (int t = 0; t < num_threads; t++) 
    {
        total_preterm += global_total_preterms[t];
        for (auto& pair : global_pt_maps[t]) master_PT[pair.first] += pair.second;
        
        for (auto& len_pair : global_L_maps[t]) 
            for (auto& val_pair : len_pair.second) 
                master_L[len_pair.first][val_pair.first] += val_pair.second;
                
        for (auto& len_pair : global_D_maps[t]) 
            for (auto& val_pair : len_pair.second) 
                master_D[len_pair.first][val_pair.first] += val_pair.second;
                
        for (auto& len_pair : global_S_maps[t]) 
            for (auto& val_pair : len_pair.second) 
                master_S[len_pair.first][val_pair.first] += val_pair.second;
    }

    // 2. 写入全局 Letters 模型
    for (auto& len_pair : master_L) {
        segment seg(1, len_pair.first);
        int id = GetNextLettersID();
        letters.emplace_back(seg);
        letters_freq[id] = 0;
        for (auto& val_pair : len_pair.second) {
            letters_freq[id] += val_pair.second;
            // 批量填入数据
            for (int k = 0; k < val_pair.second; k++) letters[id].insert(val_pair.first);
        }
    }

    // 3. 写入全局 Digits 模型
    for (auto& len_pair : master_D) {
        segment seg(2, len_pair.first);
        int id = GetNextDigitsID();
        digits.emplace_back(seg);
        digits_freq[id] = 0;
        for (auto& val_pair : len_pair.second) {
            digits_freq[id] += val_pair.second;
            for (int k = 0; k < val_pair.second; k++) digits[id].insert(val_pair.first);
        }
    }

    // 4. 写入全局 Symbols 模型
    for (auto& len_pair : master_S) {
        segment seg(3, len_pair.first);
        int id = GetNextSymbolsID();
        symbols.emplace_back(seg);
        symbols_freq[id] = 0;
        for (auto& val_pair : len_pair.second) {
            symbols_freq[id] += val_pair.second;
            for (int k = 0; k < val_pair.second; k++) symbols[id].insert(val_pair.first);
        }
    }

    // 5. 写入全局 PT (Preterminals) 模型
    for (auto& pt_pair : master_PT) 
    {
        string pt_str = pt_pair.first;
        int count = pt_pair.second;
        
        PT pt;
        // 解析序列化的高效字符串，反序列化为 PT 对象
        int i = 0;
        while (i < pt_str.length()) 
        {
            char type_char = pt_str[i++];
            int type = 0;
            if (type_char == 'L') type = 1;
            else if (type_char == 'D') type = 2;
            else if (type_char == 'S') type = 3;
            
            string len_str = "";
            while (i < pt_str.length() && pt_str[i] != '_') len_str += pt_str[i++];
            if (i < pt_str.length() && pt_str[i] == '_') i++; // 跳过分隔符
            
            segment seg(type, stoi(len_str));
            pt.insert(seg);
        }
        
        for (int j = 0; j < pt.content.size(); j += 1) {
            pt.curr_indices.emplace_back(0);
        }
        
        int id = GetNextPretermID();
        preterminals.emplace_back(pt);
        preterm_freq[id] = count;
    }
}

// ====================================================================================
// 以下为原始的基础工具函数保留 (不动)
// ====================================================================================

int model::FindPT(PT pt) {
    for (int id = 0; id < preterminals.size(); id += 1) {
        if (preterminals[id].content.size() != pt.content.size()) continue;
        bool equal_flag = true;
        for (int idx = 0; idx < preterminals[id].content.size(); idx += 1) {
            if (preterminals[id].content[idx].type != pt.content[idx].type || preterminals[id].content[idx].length != pt.content[idx].length) {
                equal_flag = false;
                break;
            }
        }
        if (equal_flag) return id;
    }
    return -1;
}

int model::FindLetter(segment seg) {
    for (int id = 0; id < letters.size(); id += 1) {
        if (letters[id].length == seg.length) return id;
    }
    return -1;
}

int model::FindDigit(segment seg) {
    for (int id = 0; id < digits.size(); id += 1) {
        if (digits[id].length == seg.length) return id;
    }
    return -1;
}

int model::FindSymbol(segment seg) {
    for (int id = 0; id < symbols.size(); id += 1) {
        if (symbols[id].length == seg.length) return id;
    }
    return -1;
}

void PT::insert(segment seg) { content.emplace_back(seg); }

void segment::insert(string value) {
    if (values.find(value) == values.end()) {
        values[value] = values.size();
        freqs[values[value]] = 1;
    } else {
        freqs[values[value]] += 1;
    }
}

void segment::order() {
    for (pair<string, int> value : values) ordered_values.emplace_back(value.first);
    std::sort(ordered_values.begin(), ordered_values.end(),
              [this](const std::string &a, const std::string &b) {
                  return freqs.at(values[a]) > freqs.at(values[b]);
              });
    for (const std::string &val : ordered_values) {
        ordered_freqs.emplace_back(freqs.at(values[val]));
        total_freq += freqs.at(values[val]);
    }
}

// 注意：原先的 model::parse 逻辑已经被完全重构整合到了 model::train 的并行 Map 阶段中
// 这里的空函数是为了防止链接时找不到符号而保留的占位符
void model::parse(string pw) { }

void segment::PrintSeg() {
    if (type == 1) cout << "L" << length;
    if (type == 2) cout << "D" << length;
    if (type == 3) cout << "S" << length;
}

void segment::PrintValues() {
    for (string iter : ordered_values) cout << iter << " freq:" << freqs[values[iter]] << endl;
}

void PT::PrintPT() {
    for (auto iter : content) iter.PrintSeg();
}

void model::print() {
    cout << "preterminals:" << endl;
    for (int i = 0; i < preterminals.size(); i += 1) {
        preterminals[i].PrintPT();
        cout << " freq:" << preterm_freq[i] << endl;
    }
    for (auto iter : ordered_pts) {
        iter.PrintPT();
        cout << " freq:" << preterm_freq[FindPT(iter)] << endl;
    }
    cout << "segments:" << endl;
    for (int i = 0; i < letters.size(); i += 1) {
        letters[i].PrintSeg();
        cout << " freq:" << letters_freq[i] << endl;
    }
    for (int i = 0; i < digits.size(); i += 1) {
        digits[i].PrintSeg();
        cout << " freq:" << digits_freq[i] << endl;
    }
    for (int i = 0; i < symbols.size(); i += 1) {
        symbols[i].PrintSeg();
        cout << " freq:" << symbols_freq[i] << endl;
    }
}

bool compareByPretermProb(const PT& a, const PT& b) {
    return a.preterm_prob > b.preterm_prob; 
}

void model::order() {
    cout << "Training phase 4: Ordering segment values and PTs..." << endl;
    for (PT pt : preterminals) {
        pt.preterm_prob = float(preterm_freq[FindPT(pt)]) / total_preterm;
        ordered_pts.emplace_back(pt);
    }
    cout << "Total PTs: " << ordered_pts.size() << endl;
    std::sort(ordered_pts.begin(), ordered_pts.end(), compareByPretermProb);
    
    cout << "Ordering letters..." << endl;
    for (int i = 0; i < letters.size(); i += 1) letters[i].order();
    
    cout << "Ordering digits..." << endl;
    for (int i = 0; i < digits.size(); i += 1) digits[i].order();
    
    cout << "Ordering symbols..." << endl;
    for (int i = 0; i < symbols.size(); i += 1) symbols[i].order();
}  