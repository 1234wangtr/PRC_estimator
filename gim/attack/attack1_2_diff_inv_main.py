import json

import numpy as np

from waterimg_class_multi_inv import *

from diff_attack import *

all_msg_tot1, all_msg_same1, all_inv_tot1, all_inv_same1 = 0,0,0,0
all_msg_tot3, all_msg_succ3, all_inv_tot3, all_inv_succ3 = 0, 0, 0, 0

all_msg_tot2, all_msg_same2, all_inv_tot2, all_inv_same2 = 0, 0, 0, 0
all_msg_tot4, all_msg_succ4, all_inv_tot4, all_inv_succ4 = 0, 0, 0, 0

all_key_plain_tot, all_key_plain_detect = 0, 0
all_dup_plain_tot, all_dup_plain_detect = 0, 0
all_key_plain_sum, all_key_plain_same = 0, 0
all_dup_plain_sum, all_dup_plain_same = 0, 0

all_key_v15_tot, all_key_v15_detect = 0, 0
all_dup_v15_tot, all_dup_v15_detect = 0, 0
all_key_v15_sum, all_key_v15_same = 0, 0
all_dup_v15_sum, all_dup_v15_same = 0, 0

all_key_v2_tot, all_key_v2_detect = 0, 0
all_dup_v2_tot, all_dup_v2_detect = 0, 0
all_key_v2_sum, all_key_v2_same = 0, 0
all_dup_v2_sum, all_dup_v2_same = 0, 0

threshold = 0.60

dup_num_tot = 0
error_num_tot = 0
error_num_tot_v15 = 0
error_num_tot_v2 = 0

def print_json_keys(file_path,t):
    global all_msg_tot1, all_msg_same1, all_inv_tot1, all_inv_same1
    global all_msg_tot3, all_msg_succ3, all_inv_tot3, all_inv_succ3
    global all_msg_tot2, all_msg_same2, all_inv_tot2, all_inv_same2
    global all_msg_tot4, all_msg_succ4, all_inv_tot4, all_inv_succ4
    global dup_num_tot, error_num_tot, error_num_tot_v15, error_num_tot_v2
    global all_key_plain_tot, all_key_plain_detect, all_dup_plain_tot, all_dup_plain_detect
    global all_key_plain_sum, all_key_plain_same, all_dup_plain_sum, all_dup_plain_same

    global all_key_v15_tot, all_key_v15_detect, all_dup_v15_tot, all_dup_v15_detect
    global all_key_v15_sum, all_key_v15_same, all_dup_v15_sum, all_dup_v15_same

    global all_key_v2_tot, all_key_v2_detect, all_dup_v2_tot, all_dup_v2_detect
    global all_key_v2_sum, all_key_v2_same, all_dup_v2_sum, all_dup_v2_same

    prc_codeword_list = []
    inv_codeword_list = []
    secret_key = []
    secret_key_dict = {}
    public_key_trans = []
    public_key = []
    otp = []
    inv_codeword_list_v1_5 = []
    inv_codeword_list_v2 = []

    check_dup = {}
    dup1, dup2 = -1,-1

    wim = None



    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)




        if 'secret_key' in data:
            secret_key = data['secret_key']
            for i in range(len(secret_key)):
                for j in range(len(secret_key[0])):
                    secret_key[i][j] = int(secret_key[i][j])
            for ele in secret_key:
                if tuple(sorted(ele)) not in secret_key_dict:
                    secret_key_dict[tuple(sorted(ele))] = 1
            

        if 'public_key' in data:
            public_key = data['public_key']
            n, k, t = len(public_key), len(public_key[0]), t
            public_key_trans = [[0 for _ in range(n)] for _ in range(k)]
            
            for i in range(len(public_key)):
                for j in range(len(public_key[i])):
                    public_key[i][j] = int(public_key[i][j])
                    public_key_trans[j][i] = (public_key[i][j])
            check_dup = find_duplicate_rows(public_key)


        if 'one_time_pad' in data:
            otp = data['one_time_pad']


        if 'prc_codeword_save' in data:
            
            prc_codeword_list = data['prc_codeword_save']
            for i in range(len(prc_codeword_list)):
                for j in range(len(prc_codeword_list[i])):
                    prc_codeword_list[i][j] = int(prc_codeword_list[i][j])

        if 'PRC_reverse_code' in data:
            inv_codeword_list = data['PRC_reverse_code']
            for i in range(len(inv_codeword_list)):
                for j in range(len(prc_codeword_list[i])):
                    inv_codeword_list[i][j] = int(inv_codeword_list[i][j])

        if 'PRC_reverse_code_v1_5' in data:
            inv_codeword_list_v1_5 = data['PRC_reverse_code_v1_5']
            for i in range(len(inv_codeword_list_v1_5)):
                for j in range(len(inv_codeword_list_v1_5[i])):
                    inv_codeword_list_v1_5[i][j] = int(inv_codeword_list_v1_5[i][j])

        if 'PRC_reverse_code_v2' in data:
            inv_codeword_list_v2 = data['PRC_reverse_code_v2']
            for i in range(len(inv_codeword_list_v2)):
                for j in range(len(inv_codeword_list_v2[i])):
                    inv_codeword_list_v2[i][j] = int(inv_codeword_list_v2[i][j])

        wim = WaterImg(t=t,public_key=public_key,otp=otp,
                       origin_msg_list=prc_codeword_list,inv_msg_list=inv_codeword_list,
                       inv_msg_list_v1_5=inv_codeword_list_v1_5,inv_msg_list_v2=inv_codeword_list_v2)
        avg_err_num = wim.avg_err_num()
        avg_err_num_v1_5 = wim.avg_err_num_v1_5()
        avg_err_num_v2 = wim.avg_err_num_v2()
        error_num_tot += avg_err_num
        error_num_tot_v15 += avg_err_num_v1_5
        error_num_tot_v2 += avg_err_num_v2
        print(f"norm={avg_err_num}  v15={avg_err_num_v1_5}  v2={avg_err_num_v2}")

        msg_tot1,msg_same1,inv_tot1,inv_same1,dup_plain_tot,dup_plain_same,dup_v15_tot,dup_v15_same,dup_v2_tot,dup_v2_same,dup_num = wim.dup_detect() 
        msg_tot2,msg_same2,inv_tot2,inv_same2,key_plain_tot,key_plain_same,key_v15_tot,key_v15_same,key_v2_tot,key_v2_same, = wim.part_key_recover() 

        dup_num_tot += dup_num
        all_msg_tot1, all_msg_same1, all_inv_tot1, all_inv_same1 = \
            all_msg_tot1+msg_tot1, all_msg_same1+msg_same1, all_inv_tot1+inv_tot1, all_inv_same1+inv_same1

        all_msg_tot2, all_msg_same2, all_inv_tot2, all_inv_same2 = \
            all_msg_tot2 + msg_tot2, all_msg_same2 + msg_same2, all_inv_tot2 + inv_tot2, all_inv_same2 + inv_same2

        all_msg_tot3 += 1
        if msg_tot1 == 0:
            all_msg_tot3 -= 1
        elif msg_same1 / msg_tot1 >= threshold:
            all_msg_succ3 += 1

        all_inv_tot3 += 1
        if inv_tot1 == 0:
            all_inv_tot3 -= 1
        elif inv_same1 / inv_tot1 >= threshold:
            all_inv_succ3 += 1

        all_msg_tot4 += 1
        if msg_tot2 == 0:
            all_msg_tot4 -= 1
        elif msg_same2 / msg_tot2 >= threshold:
            all_msg_succ4 += 1
        all_inv_tot4 += 1

        if inv_tot2 == 0:
            all_inv_tot4 -= 1
        elif inv_same2 / inv_tot2 >= threshold:
            all_inv_succ4 += 1

        all_key_plain_sum += key_plain_tot
        all_key_plain_same += key_plain_same
        if key_plain_tot > 0:
            all_key_plain_tot += 1
            if key_plain_same / key_plain_tot >= threshold:
                all_key_plain_detect += 1

        all_dup_plain_sum += dup_plain_tot
        all_dup_plain_same += dup_plain_same
        if dup_plain_tot > 0:
            all_dup_plain_tot += 1
            if dup_plain_same / dup_plain_tot >= threshold:
                all_dup_plain_detect += 1


        all_key_v15_sum += key_v15_tot
        all_key_v15_same += key_v15_same
        if key_v15_tot > 0:
            all_key_v15_tot += 1
            if key_v15_same / key_v15_tot >= threshold:
                all_key_v15_detect += 1

        all_dup_v15_sum += dup_v15_tot
        all_dup_v15_same += dup_v15_same
        if dup_v15_tot > 0:
            all_dup_v15_tot += 1
            if dup_v15_same / dup_v15_tot >= threshold:
                all_dup_v15_detect += 1


        all_key_v2_sum += key_v2_tot
        all_key_v2_same += key_v2_same
        if key_v2_tot > 0:
            all_key_v2_tot += 1
            if key_v2_same / key_v2_tot >= threshold:
                all_key_v2_detect += 1

        all_dup_v2_sum += dup_v2_tot
        all_dup_v2_same += dup_v2_same
        if dup_v2_tot > 0:
            all_dup_v2_tot += 1
            if dup_v2_same / dup_v2_tot >= threshold:
                all_dup_v2_detect += 1


    except FileNotFoundError:
        print(f"Error: file {file_path} not found")
    except json.JSONDecodeError:
        print("Error: file is not json")
    except Exception as e:
        print(f"Error: {str(e)}")

def safe_div(numerator, denominator):
    return numerator / denominator if denominator != 0 else float('NaN')

from pathlib import Path
from tqdm import tqdm
import sys
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("work_dir", type=str, help="Directory containing JSON files")
parser.add_argument('--t', type=int, help='t parameter for prc', default=3)
args = parser.parse_args()
work_dir = args.work_dir
prc_t = args.t
sys.stdout = open(os.path.join(work_dir, 'log.txt'), 'w')

files = list(Path(work_dir).glob("*.json"))

for i, file_path in enumerate(tqdm(files), start=1):
    print_json_keys(file_path,t=prc_t)

    print(f"i={i}   norm={error_num_tot/i}  v15={error_num_tot_v15/i}   v2={error_num_tot_v2/i}")
    print(f"===dup===")
    print(f"dup_num_tot={dup_num_tot}")
    print(f"All:    {all_msg_tot1}, {all_msg_same1}, {all_inv_tot1}, {all_inv_same1}")
    print(f"Detect: {all_msg_tot3}, {all_msg_succ3}, {all_inv_tot3}, {all_inv_succ3}")
    print(f"Plain All: {all_dup_plain_sum}, {all_dup_plain_same}")
    print(f"Plain Detect:  {all_dup_plain_tot}, {all_dup_plain_detect}")
    print(f"v15 All: {all_dup_v15_sum}, {all_dup_v15_same}")
    print(f"v15 Detect:  {all_dup_v15_tot}, {all_dup_v15_detect}")
    print(f"v2 All: {all_dup_v2_sum}, {all_dup_v2_same}")
    print(f"v2 Detect:  {all_dup_v2_tot}, {all_dup_v2_detect}")
    print(f"===key===")
    print(f"All:    {all_msg_tot2}, {all_msg_same2}, {all_inv_tot2}, {all_inv_same2}")
    print(f"Detect: {all_msg_tot4}, {all_msg_succ4}, {all_inv_tot4}, {all_inv_succ4}")
    print(f"Plain All: {all_key_plain_sum}, {all_key_plain_same}")
    print(f"Plain Detect:  {all_key_plain_tot}, {all_key_plain_detect}")
    print(f"v15 All: {all_key_v15_sum}, {all_key_v15_same}")
    print(f"v15 Detect:  {all_key_v15_tot}, {all_key_v15_detect}")
    print(f"v2 All: {all_key_v2_sum}, {all_key_v2_same}")
    print(f"v2 Detect:  {all_key_v2_tot}, {all_key_v2_detect}")

tot = len(files)
ATTACK1_TPR_0 = safe_div(all_msg_succ4, all_msg_tot4)
ATTACK1_TPR_SD21 = safe_div(all_inv_succ4, all_inv_tot4)
ATTACK1_TPR_SD20 = safe_div(all_key_v2_detect, all_key_v2_tot)
ATTACK1_TPR_SD15 = safe_div(all_key_v15_detect, all_key_v15_tot)
ATTACK1_FPR = safe_div(all_key_plain_detect, all_key_plain_tot)
ATTACK1_SUCCESS_RATE = safe_div(all_msg_tot4, tot)

ATTACK2_TPR_0 = safe_div(all_msg_succ3, all_msg_tot3)
ATTACK2_TPR_SD21 = safe_div(all_inv_succ3, all_inv_tot3)
ATTACK2_TPR_SD20 = safe_div(all_dup_v2_detect, all_dup_v2_tot)
ATTACK2_TPR_SD15 = safe_div(all_dup_v15_detect, all_dup_v15_tot)
ATTACK2_FPR = safe_div(all_dup_plain_detect, all_dup_plain_tot)
ATTACK2_SUCCESS_RATE = safe_div(all_msg_tot3, tot)
with open(f"{work_dir}/result.csv", "w") as f:
    f.write("Attack,TPR_0,TPR_SD21,TPR_SD20,TPR_SD15,FPR,Success Rate\n")
    f.write(f"Attack I,{ATTACK1_TPR_0},{ATTACK1_TPR_SD21},{ATTACK1_TPR_SD20},{ATTACK1_TPR_SD15},{ATTACK1_FPR},{ATTACK1_SUCCESS_RATE}\n")
    f.write(f"Attack II,{ATTACK2_TPR_0},{ATTACK2_TPR_SD21},{ATTACK2_TPR_SD20},{ATTACK2_TPR_SD15},{ATTACK2_FPR},{ATTACK2_SUCCESS_RATE}\n")
