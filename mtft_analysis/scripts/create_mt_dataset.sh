#! /bin/bash

for lang in fa; do #hi vi; do
    mkdir -p output3/en_${lang}/finalized/
    python create_mt_dataset.py lang=${lang} held_out_conf=configs/${lang}.yaml out_dir="output3/en_${lang}_leak" person_file=/projects/abeb4417/untranslatability/data/attributes/en-${lang}/person_values_en_${lang}.json
done