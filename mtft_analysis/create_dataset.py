import pandas, os, sys, numpy as np,random, json
from omegaconf import OmegaConf
from functools import reduce

def get_person_0_id(x, pos=1):

    return int(x.unique_id.strip('()').split(',')[pos])

def get_person_1_id(x, pos=3):

    return int(x.unique_id.strip('()').split(',')[pos])

def check_lgi(row):
    if row.person_conflict == True and row.context_conflict == True:
        return 1
    if row.person_conflict == True and row.switch == True:
        return 2
    else:
        return 0

def sample_by_column(df, column='lexical_gap_id', sample_sizes = [1000, 1000, 1000]):

    grouped_df = df.groupby(column)

    print(grouped_df.size())

    sampled_df_indices = []

    for i, (k, gdf) in enumerate(grouped_df):

        if isinstance(sample_sizes, int): 
            sample_size = sample_sizes if sample_sizes > 0 and sample_sizes < len(gdf) else len(gdf)
            sample = gdf.sample(n=sample_size, random_state=42)
        elif isinstance(sample_sizes[i], int):
            sample_size = sample_sizes[i] if sample_sizes[i] > 0 and sample_sizes[i] < len(gdf) else len(gdf)
            sample = gdf.sample(n=sample_size, random_state=42)
        elif isinstance(sample_sizes[i], float):
            sample = gdf.sample(frac=sample_sizes[i], random_state=42)
        sampled_df_indices.append(sample.index)

    idx = reduce(lambda x,y : x.union(y), sampled_df_indices)


    return idx

def create_double_trans_examples(x, people):

    cont_en = [x.context0_string_spec, x.context1_string_spec]
    cont_targ = [x.context0_string, x.context1_string]
    gen = [people[x.p0_id][0], people[x.p1_id][0]]
    spec = [people[x.p0_id][1], people[x.p1_id][1]]

    conts = list(zip(cont_en, cont_targ, gen, spec))
    random.seed(42)
    random.shuffle(conts)

    cont_en, cont_targ, gen, spec = zip(*conts)

    en = ' '.join(list(cont_en) + [x.question_string_spec])
    targ = ' '.join(list(cont_targ) + [x.question_string])

    return {'en' : en, 'targ' : targ, 'c1_gen': gen[0], 'c2_gen': gen[1], 'c1_spec': spec[0], 'c2_spec' : spec[1], 'type' : 2}

def create_single_trans_examples(x, cid=0, people=None):
    en = x[f'context{cid}_string_gen']
    targ = x[f'context{cid}_string']
    c1_gen = people[x['p1_id']][0]
    c1_spec = people[x['p1_id']][0]

    return {'en' : en, 'targ' : targ, 'c1_gen' : c1_gen, 'c1_spec' : c1_spec, 'c2_spec' : None, 'c2_gen' : None, 'type' : cid}
def convert_to_translation_examples(english_specific, english_general, target, person_dict):

    translation_examples = english_specific[['context0_string', 'context1_string', 'question_string', 'p0_id', 'p1_id']].merge(english_general[['context0_string', 'context1_string', 'question_string']], left_index=True, right_index=True, suffixes=['_spec', '_gen']).merge(target[['context0_string', 'context1_string', 'question_string']], left_index=True, right_index=True)
    created_double_examples = translation_examples.apply(create_double_trans_examples, axis=1, args=(person_dict,), result_type='expand')
    created_single_examples_0 = translation_examples.apply(create_single_trans_examples, axis=1, args=(0,person_dict), result_type='expand')
    created_single_examples_1 = translation_examples.apply(create_single_trans_examples, args=(1,person_dict), axis=1, result_type='expand')

    final_translation_examples = pandas.concat([created_double_examples,created_single_examples_0,created_single_examples_1], axis=0)

    final_translation_examples_dev = final_translation_examples.sample(frac=0.1, random_state=42)
    final_translation_examples_train = final_translation_examples.drop(final_translation_examples_dev.index)
    final_translation_examples_test = final_translation_examples_train.sample(n=len(final_translation_examples_dev), random_state=42)
    final_translation_examples_train = final_translation_examples_train.drop(final_translation_examples_test.index)

    return final_translation_examples_train, final_translation_examples_dev.drop_duplicates(), final_translation_examples_test.drop_duplicates() #do not drop duplicates for train as form of upsampling


if __name__ == '__main__':

    cli_conf = OmegaConf.from_cli()
    held_out_conf = OmegaConf.load(cli_conf.held_out_conf)
    config = OmegaConf.merge(cli_conf, held_out_conf)

    print(config)

    if not os.path.exists(config.out_dir):
        os.makedirs(config.out_dir, exist_ok=True)

    en_gen = pandas.read_csv(config.english_general_dataset, sep='\t')
    en_spec = pandas.read_csv(config.english_specific_dataset, sep='\t')
    targ = pandas.read_csv(config.target_dataset, sep='\t')

    for df in [en_gen, en_spec, targ]:
        df['lexical_gap_id'] = df.apply(check_lgi, axis=1)

    assert len(en_gen) == len(en_spec) and len(en_gen) == len(targ)

    with open(config.person_file, 'r') as f:
        person_values = json.load(f)['values']
        people = {x['id'] : (x['english_general'], x['english_specific']) for x in person_values}

        for person in people:
            print(f'Loaded person: {people[person]}')

    en_spec['p0_id'] = en_spec.apply(get_person_0_id, axis=1)
    en_spec['p1_id'] = en_spec.apply(get_person_1_id, axis=1)

    # Completely unseen templates and entities
    one_temp_out_domain_index = en_spec[(en_spec['c0id'].isin(config.held_out_template_ids)) | (en_spec['c1id'].isin(config.held_out_template_ids))].index
    one_ent_out_domain_index = en_spec[(en_spec['p0_id'].isin(config.held_out_entity_ids)) | (en_spec['p1_id'].isin(config.held_out_entity_ids))].index

    all_unseen_index = one_temp_out_domain_index.union(one_ent_out_domain_index)

    seen_index = en_spec.drop(all_unseen_index).index

    mt_dfs = list(convert_to_translation_examples(en_spec.loc[seen_index], en_gen.loc[seen_index], targ.loc[seen_index], people))

    mt_dfs.append(pandas.concat(mt_dfs[1:]).drop_duplicates())

    for df, split in zip(mt_dfs, ['train', 'dev', 'test', 'dtest']):

        df.to_csv(os.path.join(config.out_dir, 'finalized', f'en_{config.lang}_seen_translation_{split}.tsv'), sep='\t', index=True)

    en_spec_seen = en_spec.loc[seen_index]
    targ_seen = targ.loc[seen_index]
    seen_samples = []

    for split in ['test']:

        
        seen_sample_idx = sample_by_column(en_spec_seen, 'lexical_gap_id', sample_sizes=1000)
        seen_samples.append(seen_sample_idx)
        en_spec_seen_sample = en_spec_seen.loc[seen_sample_idx]
        targ_seen_sample = targ_seen.loc[seen_sample_idx]

        en_spec_seen_sample.to_csv(os.path.join(config.out_dir, f'en_{config.lang}_en_seen_{split}.tsv'), sep='\t', index=True)
        targ_seen_sample.to_csv(os.path.join(config.out_dir, f'en_{config.lang}_{config.lang}_seen_{split}.tsv'), sep='\t', index=True)

        en_spec_seen = en_spec_seen.drop(seen_sample_idx)

    # Start assigning idxs to unseen examples

    en_gen = en_gen.drop(seen_index)
    en_spec = en_spec.drop(seen_index)
    targ = targ.drop(seen_index)

    en_spec['unseen_idx'] = -1

    # en_spec.loc[one_temp_out_domain_index]['unseen_idx'] = 0
    # en_spec.loc[one_ent_out_domain_index]['unseen_idx'] = 1

    two_temp_out_domain_index = en_spec[(en_spec['c0id'].isin(config.held_out_template_ids)) & (en_spec['c1id'].isin(config.held_out_template_ids))].index
    two_ent_out_domain_index = en_spec[(en_spec['p0_id'].isin(config.held_out_entity_ids)) & (en_spec['p1_id'].isin(config.held_out_entity_ids))].index
    full_unseen = two_temp_out_domain_index.intersection(two_ent_out_domain_index)

    en_spec.loc[two_temp_out_domain_index.difference(all_unseen_index.difference(one_ent_out_domain_index)), 'unseen_idx'] = 0 # 2 templates unseen, 2 entites seen
    en_spec.loc[two_ent_out_domain_index.difference(all_unseen_index.difference(one_temp_out_domain_index)), 'unseen_idx'] = 1 # 2 entities unseen
    en_spec.loc[full_unseen, 'unseen_idx'] = 2

    en_spec_unseen = en_spec[en_spec['unseen_idx'] >= 0]

    sample_sizes = {
        'lexical_gap_id' : {'test' : [500, 0.9, 0.9],
                            'dev' : [500, 1.0, 1.0]},
        'unseen_idx' : {'test' : [1000,1000,1000],
                            'dev' : [1000,1000,1000]}
    }

    samples = []

    en_spec_unseen_remain = en_spec_unseen

    for split in ['test', 'dev']:

        
        sample_idx = sample_by_column(en_spec_unseen, ['unseen_idx', 'lexical_gap_id'], sample_sizes=500)
        samples.append(sample_idx)
        en_spec_sample = en_spec_unseen.loc[sample_idx]
        targ_sample = targ.loc[sample_idx]
        
        targ_sample = pandas.concat([targ_sample, en_spec_sample['unseen_idx']], axis=1)

        en_spec_sample.to_csv(os.path.join(config.out_dir, f'en_{config.lang}_en_unseen_{split}.tsv'), sep='\t', index=True)
        targ_sample.to_csv(os.path.join(config.out_dir, f'en_{config.lang}_{config.lang}_unseen_{split}.tsv'), sep='\t', index=True)

        en_spec_unseen = en_spec_unseen.drop(sample_idx)

    # Create unseen translation examples
    en_spec_unseen = en_spec_unseen_remain
    unseen_translation_index = samples[0].union(samples[1])
    en_spec_unseen_trans = en_spec_unseen.loc[unseen_translation_index]
    en_gen_unseen_trans = en_gen.loc[unseen_translation_index]
    targ_unseen_trans = targ.loc[unseen_translation_index]

    unseen_trans_mt_dfs = convert_to_translation_examples(en_spec_unseen_trans, en_gen_unseen_trans, targ_unseen_trans, people)
    unseen_trans_mt_df = pandas.concat(unseen_trans_mt_dfs).drop_duplicates()
    unseen_trans_mt_df.to_csv(os.path.join(config.out_dir, 'finalized', f'en_{config.lang}_unseen_translation_test.tsv'), sep='\t', index=True)

