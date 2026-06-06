import json

home_dir = "TBD"
id2mol_and_smiles = {}
with open(f'{home_dir}/DrugBank/id2mol_and_smiles.json', 'r') as f:
    for line in f:
        line_dict = json.loads(line)
        id2mol_and_smiles.update(line_dict)

with open(f'{home_dir}/DrugBank/node2id.json', 'r') as f:
    node2id = json.load(f)

with open(f'{home_dir}/DrugBank/drug_info.json', 'r') as f:
    drug_info = json.load(f)
    drug_info['DB13450'] = drug_info['DB00565']
    drug_info['DB09396'] = drug_info['DB00647']
    drug_info['DB09323'] = drug_info['DB01053']
    drug_info['DB11106'] = drug_info['DB14018']

id2node = {v: k for k, v in node2id.items()}

result_list = []

for idx in range(len(node2id)):
    drugbank_id = id2node[idx]

    if drugbank_id not in id2mol_and_smiles:
        print(f"Drugbank ID {drugbank_id} not found in id2mol_and_smiles.json")

    if drugbank_id not in drug_info:
        print(f"Drugbank ID {drugbank_id} not found in drug_info.json")

    smiles = id2mol_and_smiles.get(drugbank_id, {}).get('smiles', '')

    description = drug_info.get(drugbank_id, {}).get('description', '')

    pharmacodynamics = drug_info.get(drugbank_id, {}).get('pharmacodynamics', '')

    mechanism_of_action = drug_info.get(drugbank_id, {}).get('mechanism-of-action', '')

    pathways = drug_info.get(drugbank_id, {}).get('pathways', '')
    processed_pathways = None
    if pathways != None:
        processed_pathways = "pathways:\n"
        pathway = pathways["pathway"]
        if isinstance(pathway, list):
            for p in pathway:
                processed_pathways += f"{p['category']}: {p['name']}\n"
        else:
            processed_pathways += f"{pathway['category']}: {pathway['name']}\n"
    
    metabolism = drug_info.get(drugbank_id, {}).get('metabolism', '')

    protein_binding = drug_info.get(drugbank_id, {}).get('protein-binding', '')

    route_of_elimination = drug_info.get(drugbank_id, {}).get('route-of-elimination', '')

    indication = drug_info.get(drugbank_id, {}).get('indication', '')

    result_list.append({'smiles': smiles, 'description': description, 'pharmacodynamics': pharmacodynamics, 'mechanism_of_action': mechanism_of_action, 'pathway': processed_pathways, 'metabolism': metabolism, 'protein_binding': protein_binding, 'route_of_elimination': route_of_elimination, 'indication': indication})

print(len(result_list))

output_file = f'{home_dir}/DrugBank/processed_drug_list.json'
with open(output_file, 'w') as f:
    json.dump(result_list, f, indent=4)

print(f"Result list saved to {output_file}")