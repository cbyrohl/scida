#!/bin/bash
# Download one test-data file, retrying transient failures and checking that
# the result is a valid file before it is used.
#
# args: outputfolder, filename, url
set -euo pipefail

outdir=$1
fname=$2
url=$3
attempts=${TESTDATA_DOWNLOAD_ATTEMPTS:-5}

mkdir -p "$outdir"
cd "$outdir"

# Check that a downloaded file looks like what its name says it is.
# Error pages saved under the target name (e.g. GitHub's
# "618 jwt:expired" from the release-asset CDN) must not pass.
is_valid() {
    local f=$1
    [[ -s "$f" ]] || return 1
    case "$fname" in
        *.tar.gz | *.tgz)
            tar -tzf "$f" >/dev/null 2>&1
            ;;
        *.hdf5 | *.h5)
            # HDF5 signature at offset 0 or a power-of-two user-block offset.
            local off
            for off in 0 512 1024 2048 4096; do
                if [[ "$(od -An -tx1 -j "$off" -N 8 "$f" | tr -d ' \n')" == "894844460d0a1a0a" ]]; then
                    return 0
                fi
            done
            return 1
            ;;
        *)
            return 0
            ;;
    esac
}

tmp="$fname.part"
for ((i = 1; i <= attempts; i++)); do
    rm -f "$tmp"
    # Each attempt requests the release URL again, so the CDN redirect gets a
    # freshly signed token.
    if wget --no-verbose --tries=1 --timeout=60 -O "$tmp" "$url" && is_valid "$tmp"; then
        mv "$tmp" "$fname"
        break
    fi
    if ((i == attempts)); then
        echo "::error::Failed to download a valid '$fname' from $url after $attempts attempts"
        rm -f "$tmp"
        exit 1
    fi
    delay=$((5 * 2 ** (i - 1)))
    echo "::warning::Download of '$fname' failed or was invalid (attempt $i/$attempts); retrying in ${delay}s"
    sleep "$delay"
done

case "$fname" in
    *.tar.gz | *.tgz) tar -xzf "$fname" ;;
esac
