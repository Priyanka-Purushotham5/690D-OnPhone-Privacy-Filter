#!/bin/bash
set -euo pipefail
shardCount=${1:-3}
destDir=${PF:-/work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf}/data_ac
mkdir -p $destDir
curl -s "https://storage.googleapis.com/storage/v1/b/gresearch/o?prefix=android_control/android_control&fields=items(name,size)" \
  | python -c "import json,sys; [print(o['name'], o['size']) for o in json.load(sys.stdin)['items']]" > $destDir/listing.txt
cat $destDir/listing.txt
head -n $shardCount $destDir/listing.txt | while read name size; do
  file=$destDir/$(basename $name)
  if [ ! -s $file ] || [ $(stat -c %s $file) != $size ]; then
    echo "downloading $name ($((size/1000000)) MB)"
    curl -s -L -o $file "https://storage.googleapis.com/gresearch/$name"
  fi
done
ls -la $destDir
