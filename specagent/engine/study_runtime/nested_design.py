"""Zero-fit future development protocol only; not a nested training launcher."""
from .common import Blocked,digest,read,write,safe,new_output
from .train_view import prepare_live_binding
from specagent_v4.data import group_folds,verify_cell


def build_design(training):
    training.validate();cells=[]
    for seed in (42,43,44):
        outer=group_folds(training.ids,training.groups,seed,k=5)
        seen=[]
        for fold,f in enumerate(outer):
            train=training.subset(f['train_ids'])
            cell=dict(f,seed=seed,fold=fold,inner=group_folds(train.ids,train.groups,seed+1000+fold,k=3))
            verify_cell(training,cell);seen+=f['validation_ids'];cells.append(cell)
        if len(seen)!=len(training.ids) or set(seen)!=set(training.ids):raise Blocked('NESTED_OUTER_MEMBERSHIP')
    return dict(schema='DEVELOPMENT_NESTED_PROTOCOL_V21',scope='EXISTING_TRAIN_REGION_ONLY_NOT_FINAL_HOLDOUT',
        training_ids_sha=digest(list(training.ids)),groups_sha=digest(list(training.groups)),axis_sha=digest(training.axis.tolist()),
        seeds=[42,43,44],outer_folds=5,inner_folds=3,cells=cells,
        source_splitter='UNCHANGED_V4_DATA_GROUP_FOLDS;EXTERNAL_RULE_NOT_E03',inner_seed='seed+1000+outer_fold_index',
        group_semantics='SOURCE_GROUP_KEYS;SAMPLE_KEYS_DO_NOT_ESTABLISH_PHYSICAL_GROUPS',
        budget_per_method_dataset=dict(cells=15,maximum_inner_fits=1080,maximum_separate_final_refits=60),
        execution_status='DESIGN_ONLY_NESTED_PACKING_ADAPTER_NOT_IMPLEMENTED',
        stop='DO_NOT_FEED_FULL_TRAIN_PACKET_TO_A_SEARCH_SESSION_FOR_ANY_NESTED_OUTER_CELL',
        labels_exported=False,estimator_fits=0)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    binding,data,_=prepare_live_binding(read(safe(a.task)),42,return_data=True)
    value=build_design(data);value['source_training_binding_sha']=digest(binding);value['protocol_sha']=digest(value)
    root=new_output(safe(a.out));write(root/'NESTED_DEVELOPMENT_DESIGN.json',value)
    print('DESIGN_CREATED;0_FITS;TRAINING_ADAPTER_NOT_IMPLEMENTED;NO_FINAL_HOLDOUT_READ')


if __name__=='__main__':main()
