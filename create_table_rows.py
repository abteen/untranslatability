import os, sys, json, pandas

def read_file(files, lang, eval_lang, model):

    results = []
    for full_path in files:
        
        if not os.path.isfile(full_path):
            continue
        with open(full_path, 'r') as fp:
            for line in fp:
                if '[LOGREADER]' in line:
                    result_dict = json.loads(line.strip().split('[LOGREADER]')[1])
                    # print(result_dict)
                    break

        summary = {'lang' : lang, 'eval_lang' : eval_lang, 'model' : model}
        sum_tp = 0 
        sum_total = 0
        accs = []
        for lgi, res in result_dict.items():
            summary[f'lgi_{lgi}_acc'] = res['all_acc']
            summary[f'lgi_{lgi}_ans_tp'] = res['ans_tp']
            summary[f'lgi_{lgi}_ans_acc'] = res['ans_tp'] / res['ans_total'] if res['ans_total'] > 0 else 0
            summary[f'lgi_{lgi}_unans_acc'] = res['unans_tp'] / res['unans_total'] if res['unans_total'] > 0 else 0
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

    return results


if __name__ == '__main__':

    p = sys.argv[1]
    
    dfs = []

    for model in ['chatgpt', 'bloomz', 'llama7-chat', 'llama13-chat']:
        for lang in ['fa', 'hi', 'vi', 'ca', 'de']:
            for eval_lang in [lang]:
                
                # eval_lang = sys.argv[2] if sys.argv[2] == 'en' else lang
                fold = p.format(lang=lang, model=model)

                files = os.listdir(fold)
                files_to_read = [os.path.join(fold,f) for f in files if f'en-{lang}-{eval_lang}' in f]

                results = read_file(files_to_read, lang, eval_lang, model)

                df = pandas.DataFrame.from_records(results)
                dfs.append(df)
                
    df = pandas.concat(dfs)
    # final = df[['model', 'lang', 'eval_lang', 'lgi_0_ans_acc', 'lgi_0_unans_acc', 'lgi_1_ans_acc', 'lgi_2_unans_acc']].groupby(['lang','eval_lang', 'model']).mean()

    x = df.pivot_table(values = ['lgi_0_ans_acc', 'lgi_0_unans_acc', 'lgi_1_ans_acc', 'lgi_2_unans_acc'], index = ['lang', 'eval_lang'], columns='model', aggfunc='mean')
    # x = df.pivot_table(values = ['lgi_0_ans_acc', 'lgi_0_unans_acc', 'lgi_1_ans_acc', 'lgi_2_unans_acc'], index = 'model', columns=['lang', 'eval_lang'], aggfunc='mean')
    print(x)

    x.to_csv(sys.stdout)


