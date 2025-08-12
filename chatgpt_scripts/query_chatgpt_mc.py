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

def get_llm_response(samples, print_responses, max_attempts=10):

    inputs = dict(zip(samples.index, samples['llm_input']))

    openai.api_key = os.environ.get('OPENAI_KEY')
    openai.organization = os.environ.get('OPENAI_ORG')

    llm_responses = []

    try:

        for index, query in tqdm(inputs.items()):
            try_counter = 0

            if print_responses:
                print('Query: ' + query)

            while True:
                
                try:
                    response = get_chat_responses(query, system_prompt = config.system_prompt, temperature=config.temperature, n = config.n, top_p = config.top_p)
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


    parser.add_argument('--params', default='configs/chatgpt/default_params.yaml')
    parser.add_argument('--exp_conf', default='configs/chatgpt/exp.yaml')
    parser.add_argument('--input_conf')
    parser.add_argument('--force_load_original', action='store_const', const=True, default=False)

    # parser.add_argument('--translation_type', default='none', help="none when all phrases are translated individually or no translation. 'context' for when contexts are translated together, question separate, and 'all' when contexts and question are translated together")


    args, _ = parser.parse_known_args()

    cli_cfg = OmegaConf.from_cli()
    param_cfg = OmegaConf.load(args.params)
    inputs_cfg = OmegaConf.load(args.input_conf)
    exp_cfg = OmegaConf.load(args.exp_conf)

    config = OmegaConf.merge(param_cfg, exp_cfg, inputs_cfg, cli_cfg)

    out_dir = os.path.join(config.working_directory, config.output_dir)
    log_dir = os.path.join(config.working_directory, config.output_dir, config.log_dir)

    for d in [out_dir, log_dir]:
        if not os.path.exists(d):
            os.makedirs(d)

    logging.root.handlers = []
    # noinspection PyArgumentList
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, "{}-responses.log".format(config.output_name))),
            logging.StreamHandler()
        ]
    )

    logging.info(sys.argv)

    final_output_name = os.path.join(out_dir, f'{config.output_name}-responses.tsv')

    if os.path.isfile(final_output_name) and not config.force_load_original:
        logging.info(f'Found existing file with same output name {final_output_name}. loading from there.')
        original_df = pandas.read_csv(final_output_name, delimiter='\t', index_col=0)

    else:
        logging.info(f'Loading DF from given sample_df: {config.sample_df}')
        original_df = pandas.read_csv(config.sample_df, delimiter='\t', index_col=0)

        lang_map = {
        'fa' : 'Farsi',
        'en' : 'English',
        'de' : 'German',
        'vi' : 'Vietnamese',
        'ca' : 'Catalan',
        'hi' : 'Hindi'
        }

        input_prompt = config['input_prompt'].format(language=lang_map[config.lang])

        def format_llm_input_default(x):

            context_string = ' '.join([x.context1, x.context2])

            lets = ['[A]', '[B]', '[C]']
            answer_strings = [f"{let} {ans}" for let, ans in zip(lets, [x.opt1, x.opt2, x.opt3])]
            answer_string = '\nAnswer Choices:\n' + '\n'.join(answer_strings)

            answer_prompt = 'Answer: '
            
            return input_prompt + context_string + ' ' +  x.question + answer_string + '\n' + answer_prompt

        def format_llm_input_cq(x): #For use when context and question were translated together, and stored in column 'context_question_translation'

            lets = ['[A]', '[B]', '[C]']
            answer_strings = [f"{let} {ans}" for let, ans in zip(lets, [x.opt1, x.opt2, x.opt3])]
            answer_string = '\nAnswer Choices:\n' + '\n'.join(answer_strings)

            answer_prompt = 'Answer: '
            
            return input_prompt + x.context_question_translation + answer_string + '\n' + answer_prompt

        if config.translation_type == 'cq':

            original_df['llm_input'] = original_df.apply(format_llm_input_cq, axis=1)

        elif config.translation_type == 'none':

            original_df['llm_input'] = original_df.apply(format_llm_input_default, axis=1)

        else:
            
            raise ValueError(f'Unrecognized translation_type: {config.get(translation_type, "UNSET")}, set value in exp config.')
    

    if 'chatgpt_response' not in original_df.columns:
        original_df['chatgpt_response'] = numpy.nan


    # examples_to_query = original_df[original_df['chatgpt_response'].isna()]



    # We query examples where the current response is empty
    examples_to_query = original_df[original_df['chatgpt_response'].isna()]
    logging.info(f'Querying {len(examples_to_query)} examples.')

    for k,v in vars(config).items():
        logging.info(f'{k}: {v}')
        
    if len(examples_to_query) == 0:
        logging.info('No examples to query -- exiting')
        quit(1)


    for k,v in vars(args).items():
        logging.info(f'{k}: {v}')
        
    if len(examples_to_query) == 0:
        logging.info('No examples to query -- exiting')
        quit(1)



    llm_response = get_llm_response(examples_to_query, print_responses=config.print_responses)

    logging.info(f'Got {len(llm_response)} responses')

    response_df = pandas.DataFrame.from_records(llm_response).set_index('index')
    original_df.update(response_df)

    original_df.to_csv(final_output_name, sep='\t', index=True)

