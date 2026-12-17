# Invoked inside a new user, mount, network and PID namespace.
# $1 is a private mount point, $2 a read-only public projection, $3 scratch.
set -eu
mount --make-rprivate /
mount -t tmpfs -o size=32m tmpfs "$1"
cd "$1"
mkdir -p usr work tmp dev etc
mount --rbind /usr usr
findmnt --submounts --raw --noheadings --output TARGET --target "$1/usr" > mounts
while IFS= read -r target; do mount -o remount,bind,ro,nosuid,nodev "$target"; done < mounts
rm mounts
for d in bin sbin lib lib64; do ln -s "usr/$d" "$d"; done
touch dev/null
mount --bind /dev/null dev/null
if test -f /etc/ld.so.cache; then cp /etc/ld.so.cache etc/; fi
# Ubuntu publishes ImageMagick command aliases through /etc/alternatives. Only
# reproduce its image-tool aliases, never expose the host /etc or its secrets.
mkdir -p etc/alternatives
for name in convert identify magick montage mogrify compare composite; do
    if test -L "/etc/alternatives/$name"; then
        target=$(readlink -f "/etc/alternatives/$name")
        case "$target" in /usr/bin/*) ln -s "$target" "etc/alternatives/$name";; esac
    fi
done
# Read the distribution's image coder security policy inside the isolated root.
if test -d /etc/ImageMagick-6; then
    mkdir etc/ImageMagick-6
    mount --bind /etc/ImageMagick-6 etc/ImageMagick-6
    mount -o remount,bind,ro,nosuid,nodev,noexec etc/ImageMagick-6
fi
mount --bind "$3" work
# The parent created these mountpoints before any untrusted command. Scratch
# itself is never inspected by the evaluator with host path-following writes.
for name in README.md current obs history; do
    if test -e "$2/$name"; then
        test ! -L "work/$name"
        mount --bind "$2/$name" "work/$name"
        mount -o remount,bind,ro,nosuid,nodev,noexec "work/$name"
    fi
done
exec /usr/sbin/chroot . /usr/sbin/capsh --drop=all --caps= --shell=/usr/bin/env -- -i \
    PATH=/usr/local/bin:/usr/bin:/bin HOME=/work LANG=C.UTF-8 MPLBACKEND=Agg \
    bash -c 'cd /work && exec timeout -k 5 60 bash -c "$1"' memory "$4"
