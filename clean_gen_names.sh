#! /bin/bash

# model=chatgpt
# for lang in fa de vi; do
#     for seed in 42 925 998; do
#         for split in test; do

#             # mv final_dataset/en-${lang}/${split}/en_${lang}_${lang}-${seed}-tnas-mc-${split}.tsv final_dataset/en-${lang}/${split}/en_${lang}_${lang}-${seed}-mc-${split}.tsv

#             mv final_results/zero_shot_results/${model}/en-${lang}/${model}_response/en-${lang}-${lang}-chatgpt-${seed}-tnas-zero-shot-responses.tsv final_results/zero_shot_results/${model}/en-${lang}/${model}_response/en-${lang}-${lang}-chatgpt-${seed}-zero-shot-responses.tsv
#     rm -r final_results/zero_shot_results/${model}/en-${lang}/${model}_response/scores/
# done;done;done


for lang in ca fa de vi; do
    for seed in 42 925 998; do
    
    # mv final_dataset/en-${lang}/translate_test/google_translate/translation/en_${lang}_${lang}-gt_all-${seed}-tnas-mc-test.tsv final_dataset/en-${lang}/translate_test/google_translate/translation/en_${lang}_${lang}-gt_all-${seed}-mc-test.tsv
    mv final_dataset/en-${lang}/translate_test/google_translate/translation/en_${lang}_${lang}-gt_all-${seed}-mc-test-cache.tsv final_dataset/en-${lang}/translate_test/google_translate/cache/en_${lang}_${lang}-gt_all-${seed}-mc-test-cache.tsv


    # mv final_dataset/en-${lang}/translate_test/nllb/translation/en_${lang}_${lang}-nllb_all-${seed}-tnas-mc-test.tsv final_dataset/en-${lang}/translate_test/nllb/translation/en_${lang}_${lang}-nllb_all-${seed}-mc-test.tsv
    mv final_dataset/en-${lang}/translate_test/nllb/translation/en_${lang}_${lang}-nllb_all-${seed}-mc-test-cache.tsv final_dataset/en-${lang}/translate_test/nllb/cache/en_${lang}_${lang}-nllb_all-${seed}-mc-test-cache.tsv
    
    done
done