# #!/bin/bash



# # ChatGPT
# model=chatgpt
# for lang in hi; do 
# 	for f in final_results/zero_shot_results/chatgpt/en-${lang}/${model}_response/*.tsv; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/chatgpt/en-${lang}/${model}_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm ${model}
# 	done

# done

# ChatGPT translated
model=chatgpt
for lang in fa vi; do 
	for f in final_results/zero_shot_results/chatgpt/translated/nllb2/en-${lang}/${model}_response/*.tsv; do
		echo ${lang} $f 
		python score_responses_mc.py \
			--working_directory final_results/zero_shot_results/chatgpt/translated/nllb2/en-${lang}/${model}_response/ \
			--input_tsv ${f} \
			--output_dir scores/ \
			--llm ${model}
	done

done

# # BLOOM TEXT
# for lang in hi; do 
# 	for f in final_results/zero_shot_results/bloom/en-${lang}/bloomz_response/*.tsv ; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/bloom/en-${lang}/bloomz_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm bloom
# 	done

# done

# # BLOOM TEXT translated
# for lang in fa vi; do 
# 	for f in final_results/zero_shot_results/bloom/translated/nllb2/en-${lang}/bloomz_response/*.tsv ; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/bloom/translated/nllb2/en-${lang}/bloomz_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm bloom
# 	done

# done


# # LLAMA Chat
# p=13
# for lang in hi; do 
# 	for f in final_results/zero_shot_results/llama${p}-chat/en-${lang}/llama${p}-chat_response/*.tsv ; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/llama${p}-chat/en-${lang}/llama${p}-chat_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm llama
# 	done

# done

# # LLAMA Chat Translated
# p=13
# for lang in fa vi; do 
# 	for f in final_results/zero_shot_results/llama${p}-chat/translated/nllb2/en-${lang}/llama${p}-chat_response/*.tsv ; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/llama${p}-chat/translated/nllb2/en-${lang}/llama${p}-chat_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm llama
# 	done

# done

# # LLAMA TEXT
# for lang in fa de vi ca; do 
# 	for f in final_results/zero_shot_results/llama${p}-text/en-${lang}/llama${p}-text_response/*.tsv ; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/llama${p}-text/en-${lang}/llama${p}-text_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm llama
# 	done

# done





