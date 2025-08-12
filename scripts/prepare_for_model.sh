#!/bin/bash


for split in test train; do
	
		for lang in hi; do
		mkdir -p final_dataset/en-${lang}/${split}/
		for seed in 42 925 998; do

		# mkdir -p final_dataset/en-${lang}/source/

		# cp generated_examples/en-${lang}/samples/${seed}/en_${lang}_en_${seed}-${split}.tsv final_dataset/en-${lang}/source/en_${lang}_en_${seed}-${split}.tsv

		python s2model.py \
			--working_directory generated_examples/en-${lang}/samples/${seed}/ \
			--input_file en_${lang}_en_${seed}-${split}.tsv \
			--output_dir final_dataset/en-${lang}/${split}/ \
			--output_name en_${lang}_en-${seed}-mc-${split}.tsv \
			--lang en use_english_na_string=True

		python s2model.py \
			--working_directory generated_examples/en-${lang}/samples/${seed}/ \
			--input_file en_${lang}_${lang}_${seed}-${split}.tsv \
			--output_name en_${lang}_${lang}-${seed}-mc-${split}.tsv \
			--output_dir final_dataset/en-${lang}/${split}/  \
			--lang ${lang} use_english_na_string=False
done
done
done