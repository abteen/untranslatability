#!/bin/bash

# Standard train-test
for seed in 42 998 925; do 

	for lang in hi; do

		python sample_examples.py \
			--working_directory generated_examples/en-${lang}/ \
			--input_file generated_output_en-1.tsv \
			--output_dir samples/${seed}/ \
			--output_name en_${lang}_en_${seed} \
			--sample_size 1000 1000 1000 \
			--seed ${seed}

		python sample_examples.py \
			--working_directory generated_examples/en-${lang}/ \
			--input_file generated_output_${lang}-1.tsv \
			--output_dir samples/${seed}/ \
			--output_name en_${lang}_${lang}_${seed} \
			--sample_size 1000 1000 1000 \
			--seed ${seed}
	done
done

# Train - dev - test
# for seed in 42 998 925; do 

# 	for lang in en; do

# 		python sample_examples_dev.py \
# 			--working_directory generated_examples/en-${lang}/ \
# 			--input_file generated_output_en-1.tsv \
# 			--output_dir dev_samples/${seed}/ \
# 			--output_name en_${lang}_en_${seed} \
# 			--dev_sample_size 1500 1000 1000 \
# 			--test_sample_size 3000 0 0 \
# 			--seed ${seed}

# 		python sample_examples_dev.py \
# 			--working_directory generated_examples/en-${lang}/ \
# 			--input_file generated_output_${lang}-1.tsv \
# 			--output_dir dev_samples/${seed}/ \
# 			--output_name en_${lang}_${lang}_${seed} \
# 			--dev_sample_size 1500 1000 1000 \
# 			--test_sample_size 3000 0 0 \
# 			--seed ${seed}
# 	done
# done