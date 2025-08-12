#!/bin/bash

# for lang in ca hi vi; do

# 	echo ${lang}

# 	# python generate_examples_no_copy.py \
# 	# 	--person_file data/attributes/en-${lang}/person_values_en_${lang}.json \
# 	# 	--attributes_file data/attributes/en-${lang}/final_attributes_${lang}_0.json \
# 	# 	--num_attributes 1 \
# 	# 	--working_directory generated_examples/general/ \
# 	# 	--output_dir en-${lang} \
# 	# 	--output_name generated_output_${lang} \
# 	# 	--use_translation

# 	python generate_examples_no_copy.py \
# 		--person_file data/attributes/en-${lang}/person_values_en_${lang}.json \
# 		--attributes_file data/attributes/en-${lang}/final_attributes_${lang}_0.json \
# 		--num_attributes 1 \
# 		--working_directory generated_examples/general/ \
# 		--output_dir en-${lang} \
# 		--output_name generated_output_en \
# 		--use_english_general

# done

for lang in de; do

	echo ${lang}

	# python generate_examples.py \
	# 	--person_file data/attributes/en-${lang}/person_values_en_${lang}.json \
	# 	--attributes_file data/attributes/en-${lang}/final_attributes_${lang}_0.json \
	# 	--num_attributes 1 \
	# 	--working_directory generated_examples/general/ \
	# 	--output_dir en-${lang} \
	# 	--output_name generated_output_${lang} \
	# 	--use_translation 

	python generate_examples.py \
		--person_file data/attributes/en-${lang}/person_values_en_${lang}.json \
		--attributes_file data/attributes/en-${lang}/final_attributes_${lang}_0.json \
		--num_attributes 1 \
		--working_directory generated_examples/ \
		--output_dir en-${lang} \
		--output_name generated_output_en 

done