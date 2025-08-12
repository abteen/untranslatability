import json, os, sys, regex as re, csv
import numpy  as np

if __name__ == '__main__':

    fold = sys.argv[1]

    files = os.listdir(fold)
    files.sort()

    # pat = r'\[LOGREADER\](?P=<dic>.+)$'
    # pat = re.compile(pat)

    results = []
    summarized_results = []

    for f in files:

        full_path = os.path.join(fold, f)
        if not os.path.isfile(full_path):
            continue
        with open(full_path, 'r') as fp:
            for line in fp:
                if '[LOGREADER]' in line:
                    result_dict = json.loads(line.strip().split('[LOGREADER]')[1])
                    # print(result_dict)
                    break

        summary = {'file' : f}
        sum_tp = 0
        sum_total = 0
        accs = []
        for lgi, res in result_dict.items():
            summary[f'lgi_{lgi}_acc'] = res['all_acc']
            summary[f'lgi_{lgi}_ans_tp'] = res['ans_tp']
            summary[f'lgi_{lgi}_ans_inc'] = res['ans_inc']
            summary[f'lgi_{lgi}_ans_unans'] = res['ans_unans']
            summary[f'lgi_{lgi}_ans_total'] = res['ans_total']
            summary[f'lgi_{lgi}_unans_tp'] = res['unans_tp']
            summary[f'lgi_{lgi}_unans_total'] = res['unans_total']
            
            accs.append(res['all_acc'])
            sum_tp += res['tp']
            sum_total += res['total']
        summary['micro_avg_acc'] = sum_tp / sum_total
        # summary['macro_avg_acc'] = np.mean(accs)
        results.append(summary)
    #     results.append(result_dict)

    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys())
    writer.writeheader()
    for row in results:
        writer.writerow(row)
    