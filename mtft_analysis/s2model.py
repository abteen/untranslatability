import argparse, os, pandas, logging, numpy
from omegaconf import OmegaConf
import random


def check_lgi(row):
    if row.person_conflict == True and row.context_conflict == True:
        return 1
    if row.person_conflict == True and row.switch == True:
        return 2
    else:
        return 0

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--working_directory')
    parser.add_argument('--output_dir', default='llm_prepared_files/')
    parser.add_argument('--log_dir', default='logs/')

    parser.add_argument('--input_file')
    parser.add_argument('--output_name')

    # parser.add_argument('--input_cfg')

    parser.add_argument('--seed', default=42)
    parser.add_argument('--lang')

    args, _ = parser.parse_known_args()

    # input_cfg = OmegaConf.load(args.input_cfg)
    cli_cfg = OmegaConf.from_cli()

    # input_cfg = OmegaConf.merge(input_cfg, cli_cfg)

    numpy.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = os.path.join(args.working_directory, args.output_dir)
    log_dir = os.path.join(args.working_directory, args.output_dir, args.log_dir)

    for d in [out_dir, log_dir]:
        if not os.path.exists(d):
            os.makedirs(d)

    intended_log_file = os.path.join(log_dir, args.output_name)
    logging.root.handlers = []
    # noinspection PyArgumentList
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("{}-sampling.log".format(intended_log_file)),
            logging.StreamHandler()
        ]
    )

    logging.info(args)

    input_file = os.path.join(args.working_directory, args.input_file)
    df = pandas.read_csv(input_file, delimiter='\t', dtype = {'answer_string' : str, 'unique_id' : object}, index_col=0)

    df = df.drop(columns=['person_conflict', 'context_conflict', 'switch', 'intersect', 'unique_id', 'c0id', 'c1id', 'qid','alt_english_answers', 'alt_translation_forms'])

    logging.info(f'Loaded {len(df)} examples.')

    """
        Lexical gap id:
            0 : Control examples. No confusion from lexical gap conflicts.
            1 : Answerable questions which become ambiguous. 
            2 : Unanswerable questions which become answerable.
            
    """
    lang_map = {
        'fa' : 'Farsi',
        'en' : 'English',
        'de' : 'German',
        'vi' : 'Vietnamese',
        'ca' : 'Catalan'
    }

    na_string_map = {
        'en' : 'Not answerable.',
        'fa' : 'نمیتوان جواب داد.',
        'de' : 'Nicht beantwortbar.',
        'vi' : 'không trả lời được.',
        'ca' : 'No és pot respondre.',
        'hi' : 'कोई उत्तर सही नहीं है.'
    }

    # input_prompt = input_cfg['input_format'].format(language=lang_map[args.lang])

    print(df.columns)

    def create_llm_inputs(x):

        contexts = [x.context0_string, x.context1_string]
        random.shuffle(contexts)

        # context_string = ' '.join(contexts)

        na_string = na_string_map['en'] if cli_cfg.use_english_na_string else na_string_map[args.lang]

        answers = [x.context0_slot_en, x.context1_slot_en, na_string] if args.lang == 'en' else [x.context0_slot_tgt, x.context1_slot_tgt, na_string]
        random.shuffle(answers)

        # lets = ['[A]', '[B]', '[C]']
        # answer_strings = [f"{let} {ans}" for let, ans in zip(lets, answers)]
        # answer_string = '\nAnswer Choices:\n' + '\n'.join(answer_strings)
        
        for i, ans in enumerate(answers):
            if ans == x.answer_string:
                target = i
            if ans == na_string:
                na_ans = i
                if x.answer_string == 'unanswerable':
                    target = i

        # answer_prompt = 'Answer: '
        
        # return {
        #     'llm_input' : input_prompt + context_string + ' ' +  x.question_string + answer_string + '\n' + answer_prompt,
        #     'target' : target,
        #     'na_answer' : na_ans
        # }

        return {
            'lexical_gap_id' : x.lexical_gap_id,
            'unseen_id' : x.get('unseen_idx', None),
            'context1' : contexts[0],
            'context2' : contexts[1],
            'question' : x.question_string,
            'opt1' : answers[0],
            'opt2' : answers[1],
            'opt3' : answers[2],
            'target' : target,
            'na_ans' : na_ans
        }
            

        

    llm_df = df.apply(create_llm_inputs, axis=1, result_type='expand')


    llm_df.to_csv(os.path.join(args.output_dir, args.output_name), sep='\t', index=True)