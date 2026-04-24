import argparse
import json
import os

import xxhash
import tqdm
import logging
import networkx as nx
from tqdm import tqdm
import time
import datetime


valid_node_type = ['file', 'process_memory', 'task', 'mmaped_file', 'path', 'socket', 'address', 'link']
CONSOLE_ARGUMENTS = None


def hashgen(l):
    """Generate a single hash value from a list. @l is a list of
    string values, which can be properties of a node/edge. This
    function returns a single hashed integer value."""
    hasher = xxhash.xxh64()
    for e in l:
        hasher.update(e)
    return hasher.intdigest()


def parse_nodes(json_string, node_map):
    """Parse a CamFlow JSON string that may contain nodes ("activity" or "entity").
    Parsed nodes populate @node_map, which is a dictionary that maps the node's UID,
    which is assigned by CamFlow to uniquely identify a node object, to a hashed
    value (in str) which represents the 'type' of the node. """
    json_object = None
    try:
        # use "ignore" if non-decodeable exists in the @json_string
        json_object = json.loads(json_string)
    except Exception as e:
        print("Exception ({}) occurred when parsing a node in JSON:".format(e))
        print(json_string)
        exit(1)
    if "activity" in json_object:
        activity = json_object["activity"]
        for uid in activity:
            if not uid in node_map:  # only parse unseen nodes
                if "prov:type" not in activity[uid]:
                    # a node must have a type.
                    # record this issue if logging is turned on
                    if CONSOLE_ARGUMENTS.verbose:
                        logging.debug("skipping a problematic activity node with no 'prov:type': {}".format(uid))
                else:
                    node_map[uid] = activity[uid]["prov:type"]

    if "entity" in json_object:
        entity = json_object["entity"]
        for uid in entity:
            if not uid in node_map:
                if "prov:type" not in entity[uid]:
                    if CONSOLE_ARGUMENTS.verbose:
                        logging.debug("skipping a problematic entity node with no 'prov:type': {}".format(uid))
                else:
                    node_map[uid] = entity[uid]["prov:type"]


def parse_all_nodes(filename, node_map):
    """Parse all nodes in CamFlow data. @filename is the file path of
    the CamFlow data to parse. @node_map contains the mappings of all
    CamFlow nodes to their hashed attributes. """
    description = '\x1b[6;30;42m[STATUS]\x1b[0m Parsing nodes in CamFlow data from {}'.format(filename)
    pb = tqdm(desc=description, mininterval=1.0, unit=" recs")
    with open(filename, 'r') as f:
        # each line in CamFlow data could contain multiple
        # provenance nodes, we call @parse_nodes routine.
        for line in f:
            pb.update()  # for progress tracking
            parse_nodes(line, node_map)
    pb.close()


# PROV relation type configuration: (json_key, src_field, dst_field)
RELATION_TYPES = [
    ("used",            "prov:entity",       "prov:activity"),
    ("wasGeneratedBy",  "prov:activity",     "prov:entity"),
    ("wasInformedBy",   "prov:informant",    "prov:informed"),
    ("wasDerivedFrom",  "prov:usedEntity",   "prov:generatedEntity"),
    ("wasAssociatedWith", "prov:agent",      "prov:activity"),
]


def _parse_timestamp(ts_str):
    return time.mktime(datetime.datetime.strptime(ts_str, "%Y:%m:%dT%H:%M:%S").timetuple())


def _scan_timestamps(json_object, node_map, smallest_timestamp):
    """Scan a JSON line for edge timestamps, update smallest_timestamp."""
    for rel_key, src_field, dst_field in RELATION_TYPES:
        if rel_key not in json_object:
            continue
        rel_dict = json_object[rel_key]
        for uid in rel_dict:
            if "prov:type" not in rel_dict[uid]:
                continue
            if "cf:date" not in rel_dict[uid]:
                continue
            if src_field not in rel_dict[uid]:
                continue
            if dst_field not in rel_dict[uid]:
                continue
            srcUUID = rel_dict[uid][src_field]
            dstUUID = rel_dict[uid][dst_field]
            if srcUUID not in node_map:
                continue
            if dstUUID not in node_map:
                continue
            ts = _parse_timestamp(rel_dict[uid]["cf:date"])
            if smallest_timestamp is None or ts < smallest_timestamp:
                smallest_timestamp = ts
    return smallest_timestamp


def _write_edge(output, srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                noencode, stats, jiffies, adjusted_ts, jiffies_val):
    """Write a single edge to the output file."""
    if noencode:
        s, d = srcUUID, dstUUID
    else:
        s, d = hashgen([srcUUID]), hashgen([dstUUID])
    if stats:
        output.write("{}\t{}\t{}:{}:{}:{}:{}\n".format(
            s, d, srcVal, dstVal, edgetype, timestamp, adjusted_ts))
    elif jiffies:
        output.write("{}\t{}\t{}:{}:{}:{}:{}\n".format(
            s, d, srcVal, dstVal, edgetype, timestamp, jiffies_val))
    else:
        output.write("{}\t{}\t{}:{}:{}:{}\n".format(
            s, d, srcVal, dstVal, edgetype, timestamp))


def _process_edges(json_object, node_map, output, noencode, total_edges, smallest_timestamp):
    """Process all PROV relation types in a JSON line, write valid edges."""
    for rel_key, src_field, dst_field in RELATION_TYPES:
        if rel_key not in json_object:
            continue
        rel_dict = json_object[rel_key]
        for uid in rel_dict:
            if "prov:type" not in rel_dict[uid]:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}) record without type: {}".format(rel_key, uid))
                continue
            edgetype = rel_key
            if "cf:id" not in rel_dict[uid]:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}) record without logical timestamp: {}".format(rel_key, uid))
                continue
            timestamp = rel_dict[uid]["cf:id"]
            if src_field not in rel_dict[uid]:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}/{}) record without source UUID: {}".format(
                        rel_dict[uid]["prov:type"], uid))
                continue
            if dst_field not in rel_dict[uid]:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}/{}) record without destination UUID: {}".format(
                        rel_dict[uid]["prov:type"], uid))
                continue
            srcUUID = rel_dict[uid][src_field]
            dstUUID = rel_dict[uid][dst_field]
            if srcUUID not in node_map:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}/{}) record with an unseen srcUUID: {}".format(
                        rel_dict[uid]["prov:type"], uid))
                continue
            srcVal = node_map[srcUUID]
            if dstUUID not in node_map:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}/{}) record with an unseen dstUUID: {}".format(
                        rel_dict[uid]["prov:type"], uid))
                continue
            dstVal = node_map[dstUUID]
            if "cf:date" not in rel_dict[uid]:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}) record without timestamp: {}".format(rel_key, uid))
                continue
            adjusted_ts = None
            if CONSOLE_ARGUMENTS.stats:
                ts_str = rel_dict[uid]["cf:date"]
                ts = _parse_timestamp(ts_str)
                adjusted_ts = ts - smallest_timestamp
            if "cf:jiffies" not in rel_dict[uid]:
                if CONSOLE_ARGUMENTS.verbose:
                    logging.debug("edge ({}) record without jiffies: {}".format(rel_key, uid))
                continue
            jiffies_val = rel_dict[uid]["cf:jiffies"] if CONSOLE_ARGUMENTS.jiffies else None
            total_edges += 1
            _write_edge(output, srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                        noencode, CONSOLE_ARGUMENTS.stats, CONSOLE_ARGUMENTS.jiffies,
                        adjusted_ts, jiffies_val)
    return total_edges


def parse_all_edges(inputfile, outputfile, node_map, noencode):
    """Parse all edges (including their timestamp) from CamFlow data file @inputfile
    to an @outputfile. Before this function is called, parse_all_nodes should be called
    to populate the @node_map for all nodes in the CamFlow file. If @noencode is set,
    we do not hash the nodes' original UUIDs generated by CamFlow to integers. This
    function returns the total number of valid edge parsed from CamFlow dataset.

    The output edgelist has the following format for each line, if -s is not set:
        <source_node_id> \t <destination_node_id> \t <hashed_source_type>:<hashed_destination_type>:<hashed_edge_type>:<edge_logical_timestamp>
    If -s is set, each line would look like:
        <source_node_id> \t <destination_node_id> \t <hashed_source_type>:<hashed_destination_type>:<hashed_edge_type>:<edge_logical_timestamp>:<timestamp_stats>"""
    total_edges = 0
    smallest_timestamp = None
    if CONSOLE_ARGUMENTS.stats:
        description = '\x1b[6;30;42m[STATUS]\x1b[0m Scanning edges in CamFlow data from {}'.format(inputfile)
        pb = tqdm(desc=description, mininterval=1.0, unit=" recs")
        with open(inputfile, 'r') as f:
            for line in f:
                pb.update()
                json_object = json.loads(line)
                smallest_timestamp = _scan_timestamps(json_object, node_map, smallest_timestamp)
        pb.close()

    description = '\x1b[6;30;42m[STATUS]\x1b[0m Parsing edges in CamFlow data from {}'.format(inputfile)
    pb = tqdm(desc=description, mininterval=1.0, unit=" recs")
    with open(inputfile, 'r') as f, open(outputfile, "w+") as output:
        for line in f:
            pb.update()
            json_object = json.loads(line)
            total_edges = _process_edges(json_object, node_map, output, noencode,
                                         total_edges, smallest_timestamp)
        pb.close()
    return total_edges

def read_single_graph(file_name, threshold):
    graph = []
    edge_cnt = 0
    with open(file_name, 'r') as f:
        for line in f:
            try:
                edge = line.strip().split("\t")
                new_edge = [edge[0], edge[1]]
                attributes = edge[2].strip().split(":")
                source_node_type = attributes[0]
                destination_node_type = attributes[1]
                edge_type = attributes[2]
                edge_order = attributes[3]

                new_edge.append(source_node_type)
                new_edge.append(destination_node_type)
                new_edge.append(edge_type)
                new_edge.append(edge_order)
                graph.append(new_edge)
                edge_cnt += 1
            except:
                print("{}".format(line))
    graph.sort(key=lambda e: e[5])
    if len(graph) <= threshold:
        return graph
    else:
        return graph[:threshold]


def process_graph(name, threshold):
    graph = read_single_graph(name, threshold)
    result_graph = nx.DiGraph()
    cnt = 0
    for num, edge in enumerate(graph):
        cnt += 1
        src, dst, src_type, dst_type, edge_type = edge[:5]
        if src_type in valid_node_type and dst_type in valid_node_type:
            if not result_graph.has_node(src):
                result_graph.add_node(src, type=src_type)
            if not result_graph.has_node(dst):
                result_graph.add_node(dst, type=dst_type)
            if not result_graph.has_edge(src, dst):
                result_graph.add_edge(src, dst, type=edge_type)
                if bidirection:
                    result_graph.add_edge(dst, src, type='reverse_{}'.format(edge_type))
    return cnt, result_graph


node_type_list = []
edge_type_list = []
node_type_dict = {}
edge_type_dict = {}


def format_graph(g, name):
    new_g = nx.DiGraph()
    node_map = {}
    node_cnt = 0
    for n in g.nodes:
        node_map[n] = node_cnt
        new_g.add_node(node_cnt, type=g.nodes[n]['type'])
        node_cnt += 1
    for e in g.edges:
        new_g.add_edge(node_map[e[0]], node_map[e[1]], type=g.edges[e]['type'])
    for n in new_g.nodes:
        node_type = new_g.nodes[n]['type']
        if not node_type in node_type_dict:
            node_type_list.append(node_type)
            node_type_dict[node_type] = 1
        else:
            node_type_dict[node_type] += 1
    for e in new_g.edges:
        edge_type = new_g.edges[e]['type']
        if not edge_type in edge_type_dict:
            edge_type_list.append(edge_type)
            edge_type_dict[edge_type] = 1
        else:
            edge_type_dict[edge_type] += 1
    for n in new_g.nodes:
        new_g.nodes[n]['type'] = node_type_list.index(new_g.nodes[n]['type'])
    for e in new_g.edges:
        new_g.edges[e]['type'] = edge_type_list.index(new_g.edges[e]['type'])
    with open('{}.json'.format(name), 'w', encoding='utf-8') as f:
        json.dump(nx.node_link_data(new_g), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert CamFlow JSON to Unicorn edgelist')
    args = parser.parse_args()
    args.stats = False
    args.verbose = False
    args.jiffies = False
    args.input = '../data/wget/raw/'
    args.output = '../data/wget/processed/'
    args.final_output = '../data/wget/final/'
    args.noencode = False
    if not os.path.exists(args.input):
        os.mkdir(args.input)
    if not os.path.exists(args.output):
        os.mkdir(args.output)
    if not os.path.exists(args.final_output):
        os.mkdir(args.final_output)
    CONSOLE_ARGUMENTS = args

    if args.verbose:
        logging.basicConfig(filename=args.log, level=logging.DEBUG)
    cnt = 0
    fname_list = []
    for i in range(150):
        if i < 25:
            fname_list.append('wget-baseline-attack-' + str(i) + '.log')
        else:
            fname_list.append('wget-normal-' + str(i - 25) + '.log')
    for fname in fname_list:
        cnt += 1
        node_map = dict()
        parse_all_nodes(args.input + '/{}'.format(fname), node_map)
        total_edges = parse_all_edges(args.input + '/{}'.format(fname), args.output + '/{}.log'.format(cnt), node_map,
                                      args.noencode)
        if args.stats:
            total_nodes = len(node_map)
            with open(args.stats_file + '/{}.log'.format(cnt), "a+") as stats:
                stats.write("{},{},{}\n".format(args.input + '/{}'.format(fname), total_nodes, total_edges))

    bidirection = False
    threshold = 10000000 # infinity
    interaction_dict = []
    graph_cnt = 0
    result_graphs = []
    input = args.output
    base = args.final_output

    line_cnt = 0
    for i in tqdm(range(cnt)):
        single_cnt, result_graph = process_graph('{}{}.log'.format(input, i + 1), threshold)
        format_graph(result_graph, '{}{}'.format(base, i))
        line_cnt += single_cnt

    print(line_cnt // 150)
    print(len(node_type_list))
    print(node_type_dict)
    print(len(edge_type_list))
    print(edge_type_dict)

