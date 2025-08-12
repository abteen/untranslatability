import torch, pandas, random

class NllbDataset(torch.utils.data.Dataset):

    def __init__(self, df, tokenizer, tokenizer_config, subsample=1.0):
        self.df = df
        self.tokenizer = tokenizer
        self.config = tokenizer_config

        self.data = self.load_data(self.df)
        random.seed(42)
        
        print(f'data before sample: {self.data[0]}, len {len(self.data)}')
        print(subsample * len(self.data))

        self.data = random.sample(self.data, int(subsample * len(self.data)))

        print(f'data after sample: {self.data[0]}, len {len(self.data)}')

        
    def load_data(self, df):

        d = pandas.read_csv(df, sep='\t', index_col=0)
        return list(zip(d['targ'], d['en']))

    def __getitem__(self, idx):
        ex = self.data[idx]
        src = ex[0]
        tgt = ex[1]

        return self.tokenizer(src, text_target=tgt)

    def __len__(self):
        return len(self.data)