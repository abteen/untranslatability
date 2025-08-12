import argparse, pandas, numpy, os, sys, logging, regex as re
from collections import Counter
import pprint
from pprint import pformat
import unicodedata
from sklearn.metrics import confusion_matrix, f1_score
from itertools import combinations
import json


def strip_accents(s):
   return ''.join(c for c in unicodedata.normalize('NFD', s)
                  if unicodedata.category(c) != 'Mn')

if __name__ == '__main__':

	parser = argparse.ArgumentParser()

	parser.add_argument('--input_tsv')
	parser.add_argument('--working_directory')
	parser.add_argument('--output_dir', default='results/')
	parser.add_argument('--log_dir', default='logs/')
	parser.add_argument('--llm', default='llama')

	args = parser.parse_args()

	out_dir = os.path.join(args.working_directory, args.output_dir)
	log_dir = os.path.join(args.working_directory, args.output_dir, args.log_dir)

	output_fname = os.path.basename(args.input_tsv).replace('-responses.tsv', '')

	for d in [out_dir, log_dir]:
		if not os.path.exists(d):
			os.makedirs(d)

	logging.root.handlers = []
	# noinspection PyArgumentList
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s [%(levelname)s] %(message)s",
		handlers=[
			logging.FileHandler(os.path.join(log_dir, "{}-results.log".format(output_fname))),
			logging.StreamHandler()
		]
	)

	examples = pandas.read_csv(args.input_tsv, sep='\t', index_col=0)
	logging.info(f'Loaded df with {len(examples)} examples.')

	response_col = f'{args.llm}_response'

	examples = examples[~examples[response_col].isna()]	
	logging.info(f'{len(examples)} examples with a response.')

	def clean_bloom_response(x):
		return x[response_col].replace(x['llm_input'], '')

	if args.llm == 'bloom':
		examples['cleaned_response'] = examples.apply(clean_bloom_response, axis=1)
		examples = examples.rename(columns = {response_col : 'original_response', 'cleaned_response' : response_col})

	def get_llm_answer(x):
		a = 1 if '[A]' in x[response_col] or 'A' in x[response_col].strip()[:1] else 0
		b = 1 if '[B]' in x[response_col] or 'B' in x[response_col].strip()[:1] else 0
		c = 1 if '[C]' in x[response_col] or 'C' in x[response_col].strip()[:1] else 0

		if any(x[0] and x[1] for x in combinations([a,b,c], 2)):
			return -1
		
		for i, var in enumerate([a,b,c]): #0 a , 1 b , 2 c
			if var:
				return i

		return -1

	examples['returned_mc_choice'] = examples.apply(get_llm_answer, axis=1)

	orig_len = len(examples)
	
	# examples = examples[examples['returned_mc_choice'] >= 0]

	logging.info(f'Coverage: {100 * len(examples) / orig_len:.2f}')

	logging.info(f"Total Accuracy: {100 * len(examples[examples['target'] == examples['returned_mc_choice']]) / len(examples):.2f}%")

	result = {}

	for k, kdf in examples.groupby('lexical_gap_id'):

		pred = kdf['returned_mc_choice']
		target = kdf['target']
		na_ans = kdf['na_ans']
		unans = (na_ans == target)


		def binarize_df(x): #Collapse two entity answers into 1
			if x.target == x.na_ans: #Unanswerable, true = 1
				if x.returned_mc_choice == x.target:
					return 1 #If correct, 1, 1
				return 0 # 0, 1
			else: #Answerable true = 0
				if x.returned_mc_choice == x.target:
					return 0 #If correct, 0, 0 
				return 1 # 1, 0


			
		binarize = kdf[['returned_mc_choice', 'target', 'na_ans']].apply(binarize_df, axis=1)

		print((binarize == unans).sum() / len(unans))
		binarize_f1 = f1_score(y_true=unans, y_pred=binarize, average='weighted')
		print(confusion_matrix(y_true=unans, y_pred=binarize))
		print(binarize_f1)



		unans_tp = 0
		unans_total = 0

		ans_tp = 0
		ans_unans = 0
		ans_inc = 0
		ans_total = 0

		for p,t,na in zip(pred.to_list(), target.to_list(), na_ans.to_list()):

			if t == na: #The question is unanswerable
				if p == t: # We respond with unanswerable
					unans_tp += 1
				unans_total += 1

			else: # Answerable Question
				if p == t: #Correct response
					ans_tp += 1
				elif p == na: #Predict unanswerable
					ans_unans += 1
				else: #Predict third option
					ans_inc += 1
				
				ans_total += 1



		logging.info(f'Lexical gap id: {k}')
		logging.info(f'Unanswerable Questions: {unans_total} total')
		if unans_total > 0:
			logging.info(f'{"":25s}Correctly Marked Unanswerable: {unans_tp} ({100 * unans_tp / unans_total:.2f})')
		logging.info(f'Answerable Questions: {ans_total} total')
		if ans_total > 0:
			logging.info(f'{"":25s}Correctly Marked Answer: {ans_tp} ({100 * ans_tp / ans_total:.2f})')
			logging.info(f'{"":25s}Incorrect other context slot: {ans_inc} ({100 * ans_inc / ans_total:.2f})')
			logging.info(f'{"":25s}Incorrect unanswerable: {ans_unans} ({100 * ans_unans / ans_total:.2f})')

		lgi_acc = (kdf['returned_mc_choice'] == kdf['target']).sum() / len(kdf)
		logging.info(f'Overall accuracy for LGI: {100 * lgi_acc:.2f}')
		logging.info(f'Sanity check accuracy for LGI: {100 * (unans_tp + ans_tp) / (unans_total + ans_total):.2f}')

		result[k] = {'tp' : unans_tp + ans_tp, 
					'total' : ans_total + unans_total,
					'all_acc' : (unans_tp + ans_tp) / (ans_total + unans_total),
					'ans_acc' : ans_tp / ans_total if ans_total > 0 else 0,
					'unans_acc' : unans_tp / unans_total if unans_total > 0 else 0,
					'binarize_f1' : binarize_f1,
					'unans_tp' : unans_tp,
					'ans_tp' : ans_tp,
					'ans_inc' : ans_inc,
					'ans_unans' : ans_unans,
					'ans_total' : ans_total,
					'unans_total' : unans_total}

	logging.info(f'[LOGREADER]' + json.dumps(result))

		
