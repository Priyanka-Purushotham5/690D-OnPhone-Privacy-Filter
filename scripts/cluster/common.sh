export PF=${PF:-/work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf}
export REPO=$PF/privacy-filter
export HF_HOME=$PF/hf_cache
export VOCAB=$PF/models/vocab.txt
mkdir -p $PF/logs $PF/models $PF/data_ac
module load python/3.12.3 >/dev/null 2>&1
cd $REPO
