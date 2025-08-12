# #!/bin/bash

sys_prompt=data/prompts/chatgpt_sp_tune
input_prompt=data/prompts/chatgpt_api_prompt_tune

iterator=0
lang=en

fold=final_dataset/en-en/test/

# Read the files line by line and print them line by line
while IFS= read -r sp <&4; do
	while IFS= read -r prompt <&3; do

		python chatgpt_scripts/query_chatgpt_mc.py \
		--exp_conf configs/chatgpt/exp.yaml \
		--input_conf configs/chatgpt/input_format_mc_no_sys.yaml \
		sample_df=${fold}/en_en_en-42-mc-test.tsv \
		working_directory=final_results/prompt_tuning/chatgpt_prompt_tuning/en-${lang} \
		output_name=en_${lang}_en_chatgpt_42_prompt_tune_${temperature}_${iterator} \
		lang=en max_gen_len=50 input_prompt="${prompt}" system_prompt="${sp}"

		((iterator+=1))

	
done 3<"$input_prompt"
done 4<"$sys_prompt"