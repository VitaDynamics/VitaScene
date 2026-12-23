#!/bin/sh
# Assemble one cycle. The extra frame at 9.6 s, if rendered for testing, is excluded.
set -eu
frames=${1:?expected a directory of rendered frames}
output=${2:?expected an output directory}
src=$(CDPATH= cd "$(dirname "$0")" && pwd)
ffmpeg=${FFMPEG:-ffmpeg}
i=0
while [ "$i" -lt 192 ]; do
    frame=$(printf '%s/%03d.png' "$frames" "$i")
    test -s "$frame" || { echo "Missing frame $frame" >&2; exit 1; }
    i=$((i + 1))
done
mkdir -p "$output"

# The 3D camera faces straight down from 5.0 to 7.4 s. A soft front moves
# across the measured plan. Both images share the same 10.8 m field of view.
xy='(0.74*X/W+0.26*Y/H)'
weight="clip(min(2.1*(T-5)-0.4*$xy,2.1*(7.4-T)-0.4*(1-$xy)),0,1)"
mix="[0:v]trim=end_frame=192,format=gbrp[room];
[1:v]scale=900:720:flags=lanczos,format=gbrp,loop=loop=191:size=1:start=0,setpts=N/(20*TB)[plan];
[room][plan]blend=all_expr='A+(B-A)*(0.5-0.5*cos(PI*$weight))':shortest=1:enable='between(t,5,7.4)'"
"$ffmpeg" -hide_banner -loglevel error -framerate 20 -i "$frames/%03d.png" \
    -framerate 20 -i "$src/studio-plan.png" -filter_complex "$mix,split=2[video][forgif];
    [forgif]scale=500:400:flags=lanczos,format=rgb24,format=yuv444p,hqdn3d=1.5:1.5:3.5:3.5,format=rgb24,split[colors][frames];
    [colors]palettegen=max_colors=160:stats_mode=full[palette];
    [frames][palette]paletteuse=dither=none:diff_mode=rectangle[gif]" \
    -map '[video]' -c:v libx264 -pix_fmt yuv420p -preset medium -crf 16 \
    -movflags +faststart "$output/studio.mp4" \
    -map '[gif]' -loop 0 "$output/studio.gif"
