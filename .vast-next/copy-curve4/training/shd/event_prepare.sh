# Inputs from run_expanded.sh or run_input_scale.sh: root, d, task.
prepare() (
    cd "$d/data"
    case "$task" in
      speech)
        h5c++ -std=c++17 -O3 "$root/training/shd/prepare_shd.cpp" -o speech
        for s in train test; do
            gzip -dc "$s.gz" >"$s.h5"
            ./speech "$s" "$s.h5" "$s.bin" 140
        done ;;
      gesture)
        c++ -std=c++17 -O3 "$root/training/shd/prepare_gesture.cpp" -o vision
        for s in train test; do
            [[ -s $s.bin ]] && continue
            w=$(mktemp -d "$PWD/gesture.XXXXXXXX")
            tar xzf "$s.gz" -C "$w"
            if [[ $s == test ]];then cp train.users "$w";fi
            ./vision "$w" "$s"
            mv "$w/$s.bin" "$w/$s.tsv" .
            if [[ $s == train ]];then mv "$w/train.users" .;fi
            rm -rf -- "$w"
        done
        cmp train.users "$root/results/events/paired_4090/gesture/out/train.users"
        cmp test.tsv "$root/results/events/paired_4090/gesture/out/test.tsv" ;;
      har)
        if ! test -s har.zip;then
          curl -fsSL --retry 3 "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip" -o har.zip.part
          mv har.zip.part har.zip
        fi
        unzip -oq har.zip "UCI HAR Dataset.zip"
        unzip -oq "UCI HAR Dataset.zip"
        c++ -std=c++17 -O3 "$root/training/shd/prepare_har.cpp" -o inertial
        ./inertial ;;
      nmnist|ntid)
        if [[ $task == nmnist ]];then
            for s in train test;do
                unzip -oq "$s.zip" -d "$s"_raw
            done
        fi
        h5c++ -std=c++17 -O3 "$root/training/shd/prepare_digits.cpp" -o digits
        ./digits "$task" ;;
    esac
)
