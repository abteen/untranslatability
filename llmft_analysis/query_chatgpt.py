import argparse, pandas, os, logging, numpy, time, sys

from omegaconf import OmegaConf
from tqdm import tqdm, trange

from typing import List, Optional

import openai

def get_chat_responses(utterance, system_prompt=None, temperature=1, top_p=1, n=500, model="gpt-3.5-turbo-0301", role="user", return_type='text'):
    messages = [{'role': role, 'content': utterance}]
    messages = [{'role': 'system', 'content': system_prompt}] + messages if system_prompt else messages
    response = openai.ChatCompletion.create(model=model, messages=messages, temperature=temperature, top_p=top_p, n=n)

    if return_type == 'text':
        return response['choices'][0]['message']['content']

    elif return_type == 'full':
        return response

    else:
        return None

def get_llm_response(samples, print_responses=True, max_attempts=10, default_sleeper=1):

    inputs = dict(zip(samples.index, samples['llm_input']))

    openai.api_key = os.environ.get('OPENAI_KEY')
    openai.organization = "org-TxW3jjI9V2BGibRL5NOqFYxp"

    llm_responses = []

    try:

        for index, query in tqdm(inputs.items()):
            try_counter = 0
            time.sleep(default_sleeper)
            if print_responses:
                print('Query: ' + query)

            while True:
                
                try:
                    response = get_chat_responses(query, system_prompt = args.system_prompt, temperature=args.temperature, n = args.n, top_p = args.top_p)
                    if print_responses:
                        print('Response: ' + response)
                except Exception as e:
                    response = ''
                    logging.error(e)
                    try_counter += 1
                    time.sleep(10)
                    logging.warn(f'New try counter value: {try_counter}')

                if len(response) > 0 or try_counter >= max_attempts:
                    break
            
            llm_responses.append({'index' : index, 'chatgpt_response' : response})
    
    except KeyboardInterrupt as e:
        logging.error('Caught keyboard interrupt')
        return llm_responses

    return llm_responses


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--input_file')
    parser.add_argument('--output_file_name')
    parser.add_argument('--output_dir')
    parser.add_argument('--lang')
    parser.add_argument('--temperature', default=0.6)
    parser.add_argument('--top_p', default=0.9)
    parser.add_argument('--n', default=100)
    parser.add_argument('--system_prompt')
    parser.add_argument('--shots', default='zero', type=str)

    args = parser.parse_args()


    if not os.path.exists(os.path.join(args.output_dir, 'logs/')):
        os.makedirs(os.path.join(args.output_dir, 'logs/'))

    logging.root.handlers = []
    # noinspection PyArgumentList
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, 'logs/', "{}.log".format(args.output_file_name))),
            logging.StreamHandler()
        ]
    )

    out_file = os.path.join(args.output_dir, args.output_file_name) + '.tsv'

    lang_map = {
        'fa' : 'Farsi',
        'en' : 'English',
        'de' : 'German',
        'vi' : 'Vietnamese',
        'ca' : 'Catalan',
        'hi' : 'Hindi'
        }

    language = lang_map[args.lang]


    if os.path.isfile(out_file):
        logging.info(f'Found existing file with same output name {out_file}. loading from there.')
        original_df = pandas.read_csv(out_file, delimiter='\t', index_col=0)

    else:
        logging.info(f'Loading DF from given sample_df: {args.input_file}')
        original_df = pandas.read_csv(args.input_file, delimiter='\t', index_col=0)

        
        def zero_shot(x):
            return f"{language}: {x.targ}\nEnglish: "

        def one_shot_dc(x):
            return f"{language}: {x['1_shot_targ']}\nEnglish:{x['1_shot_en']}\n\n{language}: {x['targ']}\nEnglish: "

        def one_shot_sc(x):
            return f"{language}: {x['2_shot_targ']}\nEnglish:{x['2_shot_en']}\n\n{language}: {x['targ']}\nEnglish: "
        
        def two_shot_dc_sc(x):
            return f"{language}: {x['1_shot_targ']}\nEnglish:{x['1_shot_en']}\n\n{language}: {x['2_shot_targ']}\nEnglish:{x['2_shot_en']}\n\n{language}: {x['targ']}\nEnglish: "

        def two_shot_sc_dc(x):
            return f"{language}: {x['2_shot_targ']}\nEnglish:{x['2_shot_en']}\n\n{language}: {x['1_shot_targ']}\nEnglish:{x['1_shot_en']}\n\n{language}: {x['targ']}\nEnglish: "

        proc_map = {
            'zero' : zero_shot,
            '1dc' : one_shot_dc,
            '1sc' : one_shot_sc,
            '2dc_sc' : two_shot_dc_sc,
            '2sc_dc' : two_shot_sc_dc
        }
        proc_func = proc_map[args.shots]
        original_df['llm_input'] = original_df.apply(proc_func, axis=1)

        original_df = original_df.reset_index()

    if 'chatgpt_response' not in original_df.columns:
        original_df['chatgpt_response'] = numpy.nan

    examples_to_query = original_df[original_df['chatgpt_response'].isna()]
    logging.info(f'Querying {len(examples_to_query)} examples.')

    logging.info(f'Example of query: {examples_to_query.iloc[0].to_list()}')

        
    if len(examples_to_query) == 0:
        logging.info('No examples to query -- exiting')
        quit(1)


    for k,v in vars(args).items():
        logging.info(f'{k}: {v}')

    llm_response = get_llm_response(examples_to_query)

    logging.info(f'Got {len(llm_response)} responses')

    response_df = pandas.DataFrame.from_records(llm_response).set_index('index')
    original_df.update(response_df)

    original_df.to_csv(out_file, sep='\t', index=True)

    

       