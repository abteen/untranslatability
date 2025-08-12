import argparse, pandas, os, logging, numpy, time, sys

from omegaconf import OmegaConf
from tqdm import tqdm, trange

from typing import List, Optional

import fire

from llama import Llama, Dialog

from utils import ProtectedLoop


if __name__ == '__main__':

    parser = argparse.ArgumentParser()


    parser.add_argument('--llama_params', default='configs/llama/default_params.yaml')
    parser.add_argument('--input_conf', default='configs/llama/input_format_mc.yaml')
    parser.add_argument('--exp_conf', default='configs/llama/exp.yaml')

    parser.add_argument('--force_load_original', action='store_const', const=True, default=False)


    args, _ = parser.parse_known_args()

    cli_cfg = OmegaConf.from_cli()
    param_cfg = OmegaConf.load(args.llama_params)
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

    lang_map = {
        'fa' : 'Farsi',
        'en' : 'English',
        'de' : 'German',
        'vi' : 'Vietnamese',
        'ca' : 'Catalan',
        'hi' : 'Hindi'
    }

    if os.path.isfile(final_output_name) and not config.force_load_original:
        logging.info(f'Found existing file with same output name {final_output_name}. loading from there.')
        original_df = pandas.read_csv(final_output_name, delimiter='\t', index_col=0)

    else:
        logging.info(f'Loading DF from given sample_df: {config.sample_df}')
        original_df = pandas.read_csv(config.sample_df, delimiter='\t', index_col=0)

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

    if 'llama_response' not in original_df.columns:
        original_df['llama_response'] = numpy.nan

    # We query examples where the current response is empty
    examples_to_query = original_df[original_df['llama_response'].isna()]
    logging.info(f'Querying {len(examples_to_query)} examples.')


    for k,v in vars(config).items():
        logging.info(f'{k}: {v}')
        
    if len(examples_to_query) == 0:
        logging.info('No examples to query -- exiting')
        quit(1)


    examples_to_query = original_df[original_df['llama_response'].isna()]

    indices = examples_to_query.index
    inputs = examples_to_query['llm_input'].to_list()

    sys_prompt = config.get('system_prompt', '').format(lang=lang_map[config.lang])
    
    if sys_prompt:
        llama_examples = [[{"role" : "system", "content" : sys_prompt}, \
                        {"role" : "user", "content": inp}] for inp in inputs]
    else:
        llama_examples = [[{"role" : "user", "content": inp}] for inp in inputs]


    logging.info(f"Example of query: {llama_examples[0]}")

    generator = Llama.build(
        ckpt_dir=config.checkpoint_dir,
        tokenizer_path=config.tokenizer_path,
        max_seq_len=config.max_seq_len,
        max_batch_size=config.max_batch_size,
    )

    logging.info('Done building llama. ')

    results = []
    results_indices = []

    def save_responses():
        results_text = [res['generation']['content'] for res in results]

        assert len(results_text) == len(results_indices)

        logging.info(f'Got {len(results_text)} responses')

        response_df = pandas.DataFrame(data=zip(results_indices, results_text), columns=["index", 'llama_response']).set_index('index')

        original_df.update(response_df)

        original_df.to_csv(final_output_name, sep='\t', index=True)

        logging.info(f'Saved to file.')

    with ProtectedLoop() as pl:

        for i in trange(0, len(llama_examples), config.max_batch_size):
            try:
                batch_results = generator.chat_completion(
                    llama_examples[i:i+config.max_batch_size],  # type: ignore
                    max_gen_len=config.max_gen_len,
                    temperature=config.temperature,
                    top_p=config.top_p,
                )

                results.extend(batch_results)
                results_indices.extend(indices[i:i+config.max_batch_size])
            except AssertionError as e:
                logging.info(f'Caught max length error. No response for examples {i}:{i+config.max_batch_size}')
                logging.info(f'Indices: {indices[i:i+config.max_batch_size]}')


            if pl.triggered:
                save_responses()
                quit()

    save_responses()



    
    