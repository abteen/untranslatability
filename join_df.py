import pandas, os, sys

if __name__ == '__main__':

    src = sys.argv[1]
    dest = sys.argv[2]
    col = sys.argv[3]
    index_col = sys.argv[4]
    out_file = sys.argv[5]

    index_col = int(index_col) if index_col.isdigit() else False

    dest_df = pandas.read_csv(dest, sep='\t', index_col = index_col)
    src_df = pandas.read_csv(src, sep='\t', index_col=index_col)

    assert len(dest_df) == len(src_df)

    dest_df[col] = src_df[col]

    dest_df.to_csv(out_file, sep='\t')