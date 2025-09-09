#!/bin/bash

# https://di-uniroma1-hpc-user-guide.netlify.app/

copy_files_to_cluster=false
connect_with_ssh=false
start_vpn=false
pull_files_from_cluster=false # TODO: handle 'pull' of logs + rename 'cpy' to send_files or something

while getopts csvp option; do
    case $option in
        c) copy_files_to_cluster=true;;
        s) connect_with_ssh=true;;
        v) start_vpn=true;;
        p) pull_files_from_cluster=true;;
    esac
done

cognome="fraschetti"
matricola="2086686"
host="$cognome_$matricola@192.168.0.102"
path="/home/$cognome_$matricola"

move_to_cluster() {
     scp -i ~/.ssh/Uniroma1Cluster.pem -r $1 $host:$path
}

if $copy_files_to_cluster; then
    move_to_cluster reactome.sh
    move_to_cluster neo4j.conf
    move_to_cluster queries 
fi

#if $connect_with_ssh; then
    #ssh -vv -i ~/.ssh/Uniroma1Cluster.pem $host 
#fi

if $start_vpn; then
    cd frontend-hpc-di-UDP4-1194
    sudo openvpn --config ./frontend-hpc-di-UDP4-1194.ovpn
fi
