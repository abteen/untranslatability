#! /bin/bash

for lang in fa hi vi; do


    mkdir -p output2/en_${lang}/finalized/
    # python create_dataset.py lang=${lang} held_out_conf=configs/${lang}.yaml out_dir="output2/en_${lang}" person_file=/projects/abeb4417/untranslatability/data/attributes/en-${lang}/person_values_en_${lang}.json

    for seen in seen unseen; do
        for split in dev test; do
                python s2model.py \
                    --working_directory output2/en_${lang}/ \
                    --input_file en_${lang}_en_${seen}_${split}.tsv \
                    --output_dir output2/en_${lang}/finalized/ \
                    --output_name en_${lang}_en_${seen}_${split}.tsv \
                    --lang en use_english_na_string=True

                python s2model.py \
                    --working_directory output2/en_${lang}/ \
                    --input_file en_${lang}_${lang}_${seen}_${split}.tsv \
                    --output_dir output2/en_${lang}/finalized/ \
                    --output_name en_${lang}_${lang}_${seen}_${split}.tsv \
                    --lang ${lang} use_english_na_string=True
        done

    done
done