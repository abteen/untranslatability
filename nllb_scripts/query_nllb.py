import argparse, pandas, os, openai, logging, numpy, time, sys, numpy as np
from tqdm import tqdm, trange

from utils import ProtectedLoop

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

def get_translation_response(input):

    return 'test translation'


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--working_directory')
    parser.add_argument('--sample_df')
    parser.add_argument('--output_dir', default='translation/')
    parser.add_argument('--cache_dir')
    parser.add_argument('--log_dir', default='logs/')
    parser.add_argument('--output_name')
    parser.add_argument('--lang')
    parser.add_argument('--model_name', type=str)
    parser.add_argument('--tokenizer_name', type=str)

    parser.add_argument('--translation_type', default='individual', help='individiual to translate everything individually, all to translate them together, or context to translate the contexts together')

    parser.add_argument('--max_attempts', default=10, type=int, help='number of times to query the model for each example')
    parser.add_argument('--print_responses', action='store_const', const=True, default=False)
    parser.add_argument('--force_load_original', action='store_const', const=True, default=False)
    parser.add_argument('--save_col_suffix', action='store_const', const=True, default=False)

    args = parser.parse_args()

    out_dir = os.path.join(args.working_directory, args.output_dir)
    log_dir = os.path.join(args.working_directory, args.output_dir, args.log_dir)

    for d in [out_dir, log_dir]:
        if not os.path.exists(d):
            os.makedirs(d)

    logging.root.handlers = []
    # noinspection PyArgumentList
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, "{}-translated.log".format(args.output_name))),
            logging.StreamHandler()
        ]
    )

    logging.info(sys.argv)

    # final_output_name = os.path.join(out_dir, f'{args.output_name}-{args.translation_type}-translated.tsv')

    final_output_name = os.path.join(args.working_directory, args.output_dir, args.output_name) + '.tsv'
    translation_cache_file = os.path.join(args.cache_dir, f'{args.output_name}-cache.tsv')

    if args.translation_type == 'all':
        columns_to_translate = ['context_question_translation', 'opt1', 'opt2', 'opt3']
    elif args.translation_type == 'raw':
        columns_to_translate = ['targ']
    else:
        raise NotImplementedError

    if os.path.isfile(final_output_name) and not args.force_load_original:
        logging.info(f'Found existing file with same output name {final_output_name}. loading from there.')
        original_df = pandas.read_csv(final_output_name, delimiter='\t', index_col=0)

    else:
        logging.info(f'Loading DF from given sample_df: {args.sample_df}')
        original_df = pandas.read_csv(args.sample_df, delimiter='\t', index_col=0)

    if os.path.isfile(translation_cache_file) and not args.force_load_original:
        logging.info(f'Found translation cache, loading from : {translation_cache_file}')
        translation_cache = pandas.read_csv(translation_cache_file, delimiter='\t', index_col=0)

    else:
        logging.info(f'Creating new translation cache')

        def get_all_inputs():
            original_df['context_question_translation'] = original_df['context1'] + ' ' + original_df['context2'] + ' ' + original_df['question']
            return [x for col in columns_to_translate for x in original_df[col].to_list()]

        def get_raw_inputs():
            return [x for col in columns_to_translate for x in original_df[col].to_list()]

        input_func_mapper = {
            'all' : get_all_inputs,
            'raw' : get_raw_inputs
        }

        translation_inputs = input_func_mapper[args.translation_type]()

        translation_inputs = list(set(translation_inputs))

        logging.info(f'Found {len(translation_inputs)} inputs for translation from sample')

        translation_cache = pandas.DataFrame(translation_inputs, columns=['translation_input'])
        translation_cache['translation_output'] = np.nan


    inputs_to_translate = translation_cache[translation_cache['translation_output'].isna()]

    logging.info(f'Found {len(inputs_to_translate)} inputs to translate. ')

    model_name = args.model_name
    batch_size = 32

    lang_code_map = {
        'en' : 'eng_Latn',
        'de' : 'deu_Latn',
        'vi' : 'vie_Latn',
        'hi' : 'hin_Deva',
        'ca' : 'cat_Latn',
        'fa' : 'pes_Arab'
    }

    src_code = lang_code_map[args.lang]
    tgt_code = lang_code_map['en']

    if len(inputs_to_translate) > 0:

        responses = []
        response_indices = []

        tokenizer =  AutoTokenizer.from_pretrained(args.tokenizer_name, src_lang=src_code)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cuda:0")

        print('done loading model')

        indices = inputs_to_translate.index
        queries = inputs_to_translate['translation_input'].to_list()

        with ProtectedLoop() as pl:

            for i in trange(0, len(queries), batch_size):

                batch_indices = indices[i:i+batch_size]
                batch_queries = queries[i:i+batch_size]

                tokenized_batch = tokenizer(batch_queries, return_tensors='pt', padding=True).to("cuda:0")
                batch_output = model.generate(**tokenized_batch, forced_bos_token_id=tokenizer.lang_code_to_id[tgt_code], max_length=150)

                decoded_output = tokenizer.batch_decode(batch_output, skip_special_tokens=True)
                
                responses.extend(decoded_output)
                response_indices.extend(batch_indices)


                if pl.triggered:
                    break


        logging.info(f'Got {len(responses)} responses.')
        response_df = pandas.DataFrame(data=zip(response_indices, responses), columns=["index", 'translation_output']).set_index('index')


        translation_cache.update(response_df)


        translation_cache.to_csv(translation_cache_file, sep='\t', index=True)
        logging.info(f'Saved translation cache to {translation_cache_file}')

    translation_cache = translation_cache.dropna()
    translation_dict = dict(zip(translation_cache['translation_input'], translation_cache['translation_output']))

    for col in columns_to_translate:
        if args.save_col_suffix:
            original_df[col+'_translated'] = original_df[col].apply(lambda x : translation_dict.get(x, x))
        else:
            original_df[col] = original_df[col].apply(lambda x : translation_dict.get(x, x))

        logging.info(f'Translated column: {col}')

    original_df.to_csv(final_output_name, sep='\t', index=True)
