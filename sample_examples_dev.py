import argparse, os, pandas, logging, numpy
from omegaconf import OmegaConf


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
	parser.add_argument('--output_dir', default='dev_samples/')
	parser.add_argument('--log_dir', default='logs/')

	parser.add_argument('--input_file')
	parser.add_argument('--output_name')
	parser.add_argument('--seed', default=42, type=int)
	parser.add_argument('--dev_sample_size', type=int, nargs=3, default=[1000, 1000, 1000])
	parser.add_argument('--test_sample_size', type=int, nargs=3, default=[1000, 1000, 1000])

	args = parser.parse_args()

	numpy.random.seed(args.seed)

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
	df = pandas.read_csv(input_file, delimiter='\t', dtype = {'answer_string' : str, 'unique_id' : object})

	logging.info(f'Loaded {len(df)} examples.')

	"""
		Lexical gap id:
			0 : Control examples. No confusion from lexical gap conflicts.
			1 : Answerable questions which become ambiguous. 
			2 : Unanswerable questions which become answerable.
			
	"""
	df['lexical_gap_id'] = df.apply(check_lgi, axis=1)
	grouped_df = df.groupby('lexical_gap_id')

	logging.info(grouped_df.size())

	test_df = []
	dev_df = []
	training_df = []

	for k, gdf in grouped_df:
		sample_size = args.dev_sample_size[k] if args.dev_sample_size[k] > 0 and args.dev_sample_size[k] < len(gdf) else len(gdf)
		dev_sample = gdf.sample(sample_size)

		dev_df.append(dev_sample)
		gdf = gdf.drop(dev_sample.index)

		sample_size = args.test_sample_size[k] if args.test_sample_size[k] > 0 and args.test_sample_size[k] < len(gdf) else len(gdf)
		test_sample = gdf.sample(sample_size)
		test_df.append(test_sample)

		training_df.append(gdf.drop(test_sample.index))

	dev_df = pandas.concat(dev_df).reset_index(drop=True)
	test_df = pandas.concat(test_df).reset_index(drop=True)
	train_df = pandas.concat(training_df).reset_index(drop=True)

	logging.info(f'After sampling: {dev_df.groupby("lexical_gap_id").size()}')

	output_dir = os.path.join(args.working_directory, args.output_dir)

	if not os.path.exists(output_dir):
		os.makedirs(output_dir)

	test_df.to_csv(os.path.join(output_dir, f'{args.output_name}-test.tsv'), sep='\t', index=True)
	dev_df.to_csv(os.path.join(output_dir, f'{args.output_name}-dev.tsv'), sep='\t', index=True)
	train_df.to_csv(os.path.join(output_dir, f'{args.output_name}-train.tsv'), sep='\t', index=True)

	logging.info(f"Writing to {os.path.join(output_dir, f'{args.output_name}-test.tsv')}")
	logging.info(f"Writing to {os.path.join(output_dir, f'{args.output_name}-dev.tsv')}")
	logging.info(f"Writing to {os.path.join(output_dir, f'{args.output_name}-train.tsv')}")