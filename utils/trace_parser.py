import argparse
import json
import os
import random
import re

from tqdm import tqdm
import networkx as nx
import pickle as pkl


METADATA = {
    'trace':{
        'train': ['ta1-trace-e3-official-1.json', 'ta1-trace-e3-official-1.json.1', 'ta1-trace-e3-official-1.json.2', 'ta1-trace-e3-official-1.json.3'],
        'test': ['ta1-trace-e3-official-1.json', 'ta1-trace-e3-official-1.json.1', 'ta1-trace-e3-official-1.json.2', 'ta1-trace-e3-official-1.json.3', 'ta1-trace-e3-official-1.json.4']
    },
    'theia':{
            'train': ['ta1-theia-e3-official-6r.json', 'ta1-theia-e3-official-6r.json.1', 'ta1-theia-e3-official-6r.json.2', 'ta1-theia-e3-official-6r.json.3'],
            'test': ['ta1-theia-e3-official-6r.json.8']
    },
    'cadets':{
            'train': ['ta1-cadets-e3-official.json','ta1-cadets-e3-official.json.1', 'ta1-cadets-e3-official.json.2', 'ta1-cadets-e3-official-2.json.1'],
            'test': ['ta1-cadets-e3-official-2.json']
    }
}


pattern_uuid = re.compile(r'uuid\":\"(.*?)\"')
pattern_src = re.compile(r'subject\":{\"com.bbn.tc.schema.avro.cdm18.UUID\":\"(.*?)\"}')
pattern_dst1 = re.compile(r'predicateObject\":{\"com.bbn.tc.schema.avro.cdm18.UUID\":\"(.*?)\"}')
pattern_dst2 = re.compile(r'predicateObject2\":{\"com.bbn.tc.schema.avro.cdm18.UUID\":\"(.*?)\"}')
pattern_type = re.compile(r'type\":\"(.*?)\"')
pattern_time = re.compile(r'timestampNanos\":(.*?),')
pattern_file_name = re.compile(r'map\":\{\"path\":\"(.*?)\"')
pattern_process_name = re.compile(r'map\":\{\"name\":\"(.*?)\"')
pattern_netflow_object_name = re.compile(r'remoteAddress\":\"(.*?)\"')


class TraceParser:
    """Parser for DARPA TC trace/theia/cadets datasets.

    Encapsulates node/edge type mapping state so multiple datasets
    can be parsed in the same process without cross-contamination.
    """

    def __init__(self):
        self.node_type_dict = {}
        self.edge_type_dict = {}
        self.node_type_cnt = 0
        self.edge_type_cnt = 0

    def _ensure_node_type(self, type_name):
        if type_name not in self.node_type_dict:
            self.node_type_dict[type_name] = self.node_type_cnt
            self.node_type_cnt += 1
        return self.node_type_dict[type_name]

    def _ensure_edge_type(self, type_name):
        if type_name not in self.edge_type_dict:
            self.edge_type_dict[type_name] = self.edge_type_cnt
            self.edge_type_cnt += 1
        return self.edge_type_dict[type_name]

    def read_single_graph(self, dataset, malicious, path, test=False):
        g = nx.DiGraph()
        print('converting {} ...'.format(path))
        file_path = '../data/{}/'.format(dataset) + path + '.txt'
        with open(file_path, 'r') as f:
            lines = []
            for l in f.readlines():
                split_line = l.split('\t')
                src, src_type, dst, dst_type, edge_type, ts = split_line
                ts = int(ts)
                if not test:
                    if src in malicious or dst in malicious:
                        if src in malicious and src_type != 'MemoryObject':
                            continue
                        if dst in malicious and dst_type != 'MemoryObject':
                            continue

                self._ensure_node_type(src_type)
                self._ensure_node_type(dst_type)
                self._ensure_edge_type(edge_type)
                if 'READ' in edge_type or 'RECV' in edge_type or 'LOAD' in edge_type:
                    lines.append([dst, src, dst_type, src_type, edge_type, ts])
                else:
                    lines.append([src, dst, src_type, dst_type, edge_type, ts])
            lines.sort(key=lambda l: l[5])

        node_map = {}
        node_type_map = {}
        node_cnt = 0
        node_list = []
        for l in lines:
            src, dst, src_type, dst_type, edge_type = l[:5]
            src_type_id = self.node_type_dict[src_type]
            dst_type_id = self.node_type_dict[dst_type]
            edge_type_id = self.edge_type_dict[edge_type]
            if src not in node_map:
                node_map[src] = node_cnt
                g.add_node(node_cnt, type=src_type_id)
                node_list.append(src)
                node_type_map[src] = src_type
                node_cnt += 1
            if dst not in node_map:
                node_map[dst] = node_cnt
                g.add_node(node_cnt, type=dst_type_id)
                node_type_map[dst] = dst_type
                node_list.append(dst)
                node_cnt += 1
            if not g.has_edge(node_map[src], node_map[dst]):
                g.add_edge(node_map[src], node_map[dst], type=edge_type_id)
        return node_map, g

    def preprocess_dataset(self, dataset):
        id_nodetype_map = {}
        id_nodename_map = {}
        data_dir = '../data/{}/'.format(dataset)
        for file in os.listdir(data_dir):
            if 'json' in file and not '.txt' in file and not 'names' in file and not 'types' in file and not 'metadata' in file:
                print('reading {} ...'.format(file))
                with open(data_dir + file, 'r', encoding='utf-8') as f:
                    for line in tqdm(f):
                        if 'com.bbn.tc.schema.avro.cdm18.Event' in line or 'com.bbn.tc.schema.avro.cdm18.Host' in line:
                            continue
                        if 'com.bbn.tc.schema.avro.cdm18.TimeMarker' in line or 'com.bbn.tc.schema.avro.cdm18.StartMarker' in line:
                            continue
                        if 'com.bbn.tc.schema.avro.cdm18.UnitDependency' in line or 'com.bbn.tc.schema.avro.cdm18.EndMarker' in line:
                            continue
                        if len(pattern_uuid.findall(line)) == 0:
                            print(line)
                        uuid = pattern_uuid.findall(line)[0]
                        subject_type = pattern_type.findall(line)

                        if len(subject_type) < 1:
                            if 'com.bbn.tc.schema.avro.cdm18.MemoryObject' in line:
                                subject_type = 'MemoryObject'
                            if 'com.bbn.tc.schema.avro.cdm18.NetFlowObject' in line:
                                subject_type = 'NetFlowObject'
                            if 'com.bbn.tc.schema.avro.cdm18.UnnamedPipeObject' in line:
                                subject_type = 'UnnamedPipeObject'
                        else:
                            subject_type = subject_type[0]

                        if uuid == '00000000-0000-0000-0000-000000000000' or subject_type in ['SUBJECT_UNIT']:
                            continue
                        id_nodetype_map[uuid] = subject_type
                        if 'FILE' in subject_type and len(pattern_file_name.findall(line)) > 0:
                            id_nodename_map[uuid] = pattern_file_name.findall(line)[0]
                        elif subject_type == 'SUBJECT_PROCESS' and len(pattern_process_name.findall(line)) > 0:
                            id_nodename_map[uuid] = pattern_process_name.findall(line)[0]
                        elif subject_type == 'NetFlowObject' and len(pattern_netflow_object_name.findall(line)) > 0:
                            id_nodename_map[uuid] = pattern_netflow_object_name.findall(line)[0]

        for key in METADATA[dataset]:
            for file in METADATA[dataset][key]:
                txt_path = data_dir + file + '.txt'
                if os.path.exists(txt_path):
                    continue
                with open(data_dir + file, 'r', encoding='utf-8') as f, \
                     open(txt_path, 'w', encoding='utf-8') as fw:
                    print('processing {} ...'.format(file))
                    for line in tqdm(f):
                        if 'com.bbn.tc.schema.avro.cdm18.Event' in line:
                            edgeType = pattern_type.findall(line)[0]
                            timestamp = pattern_time.findall(line)[0]
                            srcId = pattern_src.findall(line)

                            if len(srcId) == 0:
                                continue
                            srcId = srcId[0]
                            if srcId not in id_nodetype_map:
                                continue
                            srcType = id_nodetype_map[srcId]
                            dstId1 = pattern_dst1.findall(line)
                            if len(dstId1) > 0 and dstId1[0] != 'null':
                                dstId1 = dstId1[0]
                                if dstId1 not in id_nodetype_map:
                                    continue
                                dstType1 = id_nodetype_map[dstId1]
                                this_edge1 = '{}\t{}\t{}\t{}\t{}\t{}\n'.format(
                                    srcId, srcType, dstId1, dstType1, edgeType, timestamp)
                                fw.write(this_edge1)

                            dstId2 = pattern_dst2.findall(line)
                            if len(dstId2) > 0 and dstId2[0] != 'null':
                                dstId2 = dstId2[0]
                                if dstId2 not in id_nodetype_map:
                                    continue
                                dstType2 = id_nodetype_map[dstId2]
                                this_edge2 = '{}\t{}\t{}\t{}\t{}\t{}\n'.format(
                                    srcId, srcType, dstId2, dstType2, edgeType, timestamp)
                                fw.write(this_edge2)

        if len(id_nodename_map) != 0:
            with open(data_dir + 'names.json', 'w', encoding='utf-8') as fw:
                json.dump(id_nodename_map, fw)
        if len(id_nodetype_map) != 0:
            with open(data_dir + 'types.json', 'w', encoding='utf-8') as fw:
                json.dump(id_nodetype_map, fw)

    def read_graphs(self, dataset):
        malicious_entities_path = '../data/{}/{}.txt'.format(dataset, dataset)
        with open(malicious_entities_path, 'r') as f:
            malicious_entities = set()
            for l in f.readlines():
                malicious_entities.add(l.lstrip().rstrip())

        self.preprocess_dataset(dataset)
        train_gs = []
        for file in METADATA[dataset]['train']:
            _, train_g = self.read_single_graph(dataset, malicious_entities, file, False)
            train_gs.append(train_g)
        test_gs = []
        test_node_map = {}
        count_node = 0
        for file in METADATA[dataset]['test']:
            node_map, test_g = self.read_single_graph(dataset, malicious_entities, file, True)
            assert len(node_map) == test_g.number_of_nodes()
            test_gs.append(test_g)
            for key in node_map:
                if key not in test_node_map:
                    test_node_map[key] = node_map[key] + count_node
            count_node += test_g.number_of_nodes()

        data_dir = '../data/{}/'.format(dataset)
        names_path = data_dir + 'names.json'
        types_path = data_dir + 'types.json'
        if os.path.exists(names_path) and os.path.exists(types_path):
            with open(names_path, 'r', encoding='utf-8') as f:
                id_nodename_map = json.load(f)
            with open(types_path, 'r', encoding='utf-8') as f:
                id_nodetype_map = json.load(f)
            final_malicious_entities = []
            malicious_names = []
            with open(data_dir + 'malicious_names.txt', 'w', encoding='utf-8') as f:
                for e in malicious_entities:
                    if e in test_node_map and e in id_nodetype_map and id_nodetype_map[e] != 'MemoryObject' and id_nodetype_map[e] != 'UnnamedPipeObject':
                        final_malicious_entities.append(test_node_map[e])
                        if e in id_nodename_map:
                            malicious_names.append(id_nodename_map[e])
                            f.write('{}\t{}\n'.format(e, id_nodename_map[e]))
                        else:
                            malicious_names.append(e)
                            f.write('{}\t{}\n'.format(e, e))
        else:
            final_malicious_entities = []
            malicious_names = []
            with open(data_dir + 'malicious_names.txt', 'w', encoding='utf-8') as f:
                for e in malicious_entities:
                    if e in test_node_map:
                        final_malicious_entities.append(test_node_map[e])
                        malicious_names.append(e)
                        f.write('{}\t{}\n'.format(e, e))

        with open(data_dir + 'malicious.pkl', 'wb') as f:
            pkl.dump((final_malicious_entities, malicious_names), f)
        with open(data_dir + 'train.pkl', 'wb') as f:
            pkl.dump([nx.node_link_data(train_g) for train_g in train_gs], f)
        with open(data_dir + 'test.pkl', 'wb') as f:
            pkl.dump([nx.node_link_data(test_g) for test_g in test_gs], f)


# Module-level convenience functions for backward compatibility.
# These use a shared parser instance; for multi-dataset use in the same
# process, instantiate TraceParser directly.
_global_parser = None

def _get_parser():
    global _global_parser
    if _global_parser is None:
        _global_parser = TraceParser()
    return _global_parser


def read_single_graph(dataset, malicious, path, test=False):
    return _get_parser().read_single_graph(dataset, malicious, path, test)


def preprocess_dataset(dataset):
    _get_parser().preprocess_dataset(dataset)


def read_graphs(dataset):
    _get_parser().read_graphs(dataset)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CDM Parser')
    parser.add_argument("--dataset", type=str, default="trace")
    args = parser.parse_args()
    if args.dataset not in ['trace', 'theia', 'cadets']:
        raise NotImplementedError
    read_graphs(args.dataset)
