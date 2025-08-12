#! /bin/bash

for lang in fa fa fa; do
    for shot in zero 1dc 1sc 2dc_sc 2sc_dc; do
    python query_chatgpt.py --input_file output/${lang}/examples.tsv --output_dir chatgpt_outputs/${lang} --output_file_name ${lang}_${shot}_responses --lang ${lang} --shots ${shot}
done; done