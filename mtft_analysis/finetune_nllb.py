import random, sys, os, pandas, numpy as np 
from omegaconf import OmegaConf

from transformers import NllbTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Trainer

from cust_datasets import NllbDataset

if __name__ == '__main__':


    cli_conf = OmegaConf.from_cli()
    model_conf = OmegaConf.load(cli_conf.model_config)
    config = OmegaConf.merge(model_conf,cli_conf)

    lang_code_map = {
        'en' : 'eng_Latn',
        'de' : 'deu_Latn',
        'vi' : 'vie_Latn',
        'hi' : 'hin_Deva',
        'ca' : 'cat_Latn',
        'fa' : 'pes_Arab'
    }

    print(config)

    tokenizer = NllbTokenizer.from_pretrained(config.checkpoint, src_lang=lang_code_map[config.src_lang], tgt_lang=lang_code_map[config.tgt_lang])

    train_dataset = NllbDataset(config.train_df, tokenizer=tokenizer, tokenizer_config=config.tokenizer_config)
    dev_dataset = NllbDataset(config.dev_df, tokenizer=tokenizer, tokenizer_config=config.tokenizer_config)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, max_length=256)

    training_arguments = Seq2SeqTrainingArguments(
        output_dir=config.output_dir,
        **config.training_arguments
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(config.checkpoint)

    trainer = Trainer(
        model=model,
        train_dataset = train_dataset,
        eval_dataset = dev_dataset,
        args=training_arguments,
        data_collator=collator
    )

    trainer.train()

    save_dir = os.path.join(config.output_dir, 'final_model/')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    model.save_pretrained(save_dir)
