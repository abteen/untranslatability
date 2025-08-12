#! /bin/bash

for lang in fa hi vi; do

    for steps in 25 50 100 250; do

    python finetune_nllb.py \
        model_config=configs/nllb/model.yaml \
        train_df=output3/en_${lang}/finalized/en_${lang}_seen_translation_train.tsv \
        dev_df=output3/en_${lang}/finalized/en_${lang}_seen_translation_dev.tsv \
        src_lang=${lang} tgt_lang=en \
        output_dir="/rc_scratch/abeb4417/mtft_nllb_finetune_mt/nllb-200-distilled-600m/en_${lang}/${steps}" \
        training_arguments.max_steps=${steps}

    done

done