"""TraceDR offline patient graph construction."""

import numpy as np
import torch
from torch.utils.data.dataloader import default_collate


def person_to_query(person, delimiter):
    onmedicine = ",".join([item["name"] for item in person["on_medicine"]])
    group = ",".join(person["group"])
    symptom = ",".join(person["symptom"])
    diagnosis = ",".join(person["diagnosis"])
    antecedents = ",".join(person["antecedents"])
    allergen = ",".join(person["allergen"])
    query = f"{person['age']} {delimiter} {group} {delimiter} {person['gender']} {delimiter} {diagnosis} {delimiter} {symptom} {delimiter} {antecedents} {delimiter} {onmedicine} {delimiter} {allergen}"
    return query


def get_evidence_text(evidence):
    treat = evidence["treat"]
    caution = evidence["caution"]
    interaction = evidence["interaction"]
    ingredients = evidence["ingredients"]

    treat_values = [item["treat"] for item in treat if item["treat"] is not None]
    if not treat_values:
        treatments_string = "None"
    else:
        treatments_string = ", ".join(treat_values)

    caution_values = [
        item["crowd"] + item["caution_level"]
        for item in caution
        if item.get("crowd") is not None and item.get("caution_level") is not None
    ]
    caution_string = ", ".join(caution_values) if caution_values else "None"

    interaction_values = [item["name"] for item in interaction if item.get("name") is not None]
    interaction_string = ", ".join(interaction_values) if interaction_values else "None"

    ingredients_values = [
        item["ingredient"] for item in ingredients if item.get("ingredient") is not None
    ]
    ingredients_string = ", ".join(ingredients_values) if ingredients_values else "None"

    name = evidence["name"]
    query = f"药名:{name} || 治疗:{treatments_string} || 禁用:{caution_string} || 成分:{ingredients_string} || 相互作用:{interaction_string}"
    return query


class ContinueWithNext(Exception):
    pass


def collate_fn(batch):
    """Collate the input data for the batch."""

    def _is_vector(obj):
        return (type(obj) is torch.Tensor) or (
            type(obj).__module__ == np.__name__ and obj.dtype == np.float32
        )

    elem = batch[0]
    instances = {
        key: default_collate([d[key] for d in batch]) for key in elem if _is_vector(elem[key])
    }
    mappings = {key: [d[key] for d in batch] for key in elem if not _is_vector(elem[key])}
    instances.update(mappings)
    return instances


class TraceDRDataset:
    def prepare_turn(self, idx, turn, train=False):
        """prepare one sample"""
        # Basic information
        tsf = person_to_query(turn["people"], self.tsf_delimiter)
        question = person_to_query(turn["people"], self.tsf_delimiter)
        topk_drugs = list(turn["top_k_drugs"].values())
        gold_answers = [
            item.get("drugid", item.get("drugbank_id"))
            for item in turn["people"]["medicine"]
            if isinstance(item, dict) and item.get("drugid", item.get("drugbank_id"))
        ]
        onmedicine = list(turn["people"]["on_medicine"])

        # Historical medicines are retained first, then BM25 candidates fill
        # the remaining evidence slots.  The released implementation sliced
        # the combined list by ``max_evidences-len(history)`` a second time,
        # unintentionally discarding candidates for long histories.
        history = onmedicine[: self.max_evidences]
        evidences = history + topk_drugs
        unique_evidences = []
        seen_drugs = set()
        for evidence in evidences:
            drug_id = evidence.get("drugid")
            if not drug_id or drug_id in seen_drugs:
                continue
            seen_drugs.add(drug_id)
            unique_evidences.append(evidence)
            if len(unique_evidences) == self.max_evidences:
                break
        evidences = unique_evidences

        # check if the answer exists
        if train:
            has_answer = any(evidence["drugid"] in gold_answers for evidence in evidences)
            if not has_answer:
                raise ContinueWithNext("No answer present in top evidences.")

        # mappings from entities and evidences to their index in the matrices
        entity_to_id = {}
        evidence_to_id = {}

        # mappings from local ids in matrixes to entity/evidence
        id_to_entity = np.zeros(self.max_entities, dtype=object)
        id_to_evidence = np.zeros(self.max_evidences, dtype=object)

        # initialize evidence and entity matrixes: |E| x d, |Ɛ| x d
        entities_list = []
        evidences_list = []

        # mappings from local ids in matrixes to entity/evidence
        ent_to_ev = np.zeros((self.max_entities, self.max_evidences), dtype=np.float32)
        ev_to_ent = np.zeros((self.max_evidences, self.max_entities), dtype=np.float32)

        # gold answer distribution
        entity_labels = np.zeros(self.max_entities, dtype=np.float32)
        evidence_labels = np.zeros(self.max_evidences, dtype=np.float32)

        num_entities = 0
        num_evidences = 0

        # iterate through evidences retrieved
        for evidence in evidences:
            evidence_text = get_evidence_text(evidence)
            evidence["evidence_text"] = evidence_text
            contain_entities = []

            # add evidence
            g_ev_id = evidence_to_id.get(evidence["drugid"])
            if g_ev_id is None:
                g_ev_id = num_evidences
                id_to_evidence[g_ev_id] = evidence
                num_evidences += 1
                evidence_to_id[evidence["drugid"]] = g_ev_id
                evidence["g_id"] = g_ev_id
                evidences_list.append(evidence)

            # add drug entity
            drug_entity = {
                "id": evidence["drugid"],
                "g_id": num_entities,
                "drugid": evidence["drugid"],
                "label": evidence["name"],
                "CMAN": evidence["CMAN"],
                "type": "药品",
            }
            contain_entities.append(drug_entity)

            if num_entities < (self.max_entities - 1):
                entity_id = evidence["drugid"]
                id_to_entity[num_entities] = drug_entity
                entity_to_id[entity_id] = num_entities
                entities_list.append(drug_entity)

                # set answer label
                if evidence["drugid"] in gold_answers:
                    entity_labels[num_entities] = 1
                    drug_entity["is_answer"] = True
                else:
                    drug_entity["is_answer"] = False

                #  set entries in adj. matrixes
                ent_to_ev[num_entities, g_ev_id] = 1
                ev_to_ent[g_ev_id, num_entities] = 1
                num_entities += 1

            # add other entity types
            for entity_type, entities_data in [
                ("治疗", evidence["treat"]),
                ("禁用", evidence["caution"]),
                ("成分", evidence["ingredients"]),
                ("相互作用", evidence["interaction"]),
            ]:
                for entity in entities_data:
                    if num_entities >= (self.max_entities - 1):
                        break

                    entity["type"] = entity_type
                    if entity_type == "治疗":
                        entity["id"] = entity["treat_id"]
                        entity_id = entity["treat"]
                        entity["label"] = entity_id
                    elif entity_type == "禁用":
                        entity["id"] = entity["crowd_id"]
                        entity_id = entity["crowd"]
                        entity["label"] = entity_id
                    elif entity_type == "成分":
                        entity["id"] = entity.get("ingredient_id")
                        entity_id = entity.get("ingredient")
                        entity["label"] = entity_id
                    elif entity_type == "相互作用":
                        entity["id"] = entity.get("interaction_id")
                        entity_id = entity["name"]
                        entity["label"] = entity_id

                    g_ent_id = entity_to_id.get(entity_id)
                    if g_ent_id is None:
                        g_ent_id = num_entities
                        id_to_entity[g_ent_id] = entity
                        num_entities += 1
                        entity_to_id[entity_id] = g_ent_id
                        entity["g_id"] = g_ent_id
                        entities_list.append(entity)
                    else:
                        entity["g_id"] = g_ent_id

                    entity["is_answer"] = False
                    contain_entities.append(entity)
                    ent_to_ev[g_ent_id, g_ev_id] = 1
                    ev_to_ent[g_ev_id, g_ent_id] = 1

            evidence["contain_entities"] = contain_entities

            # 标记answering evidence
            has_answer_entity = any(
                entity["drugid"] in gold_answers
                for entity in contain_entities
                if entity["type"] == "药品"
            )
            if has_answer_entity:
                evidence_labels[g_ev_id] = 1
                evidence["is_answering_evidence"] = True
            else:
                evidence["is_answering_evidence"] = False

        # transform to tensor
        ent_to_ev = torch.from_numpy(ent_to_ev).to_sparse()
        ent_to_ev.requires_grad = False
        ev_to_ent = torch.from_numpy(ev_to_ent).to_sparse()
        ev_to_ent.requires_grad = False
        entity_labels = torch.from_numpy(entity_labels).type(torch.LongTensor)
        entity_labels.requires_grad = False
        evidence_labels = torch.from_numpy(evidence_labels).type(torch.LongTensor)
        evidence_labels.requires_grad = False

        # create mask
        entity_mask = num_entities * [1] + (self.max_entities - num_entities) * [0]
        entity_mask = torch.FloatTensor(entity_mask)
        evidence_mask = num_evidences * [1] + (self.max_evidences - num_evidences) * [0]
        evidence_mask = torch.FloatTensor(evidence_mask)

        # padding
        entities_list = entities_list + (self.max_entities - num_entities) * [
            {"id": "", "label": "", "type": ""}
        ]
        evidences_list = evidences_list + (self.max_evidences - num_evidences) * [
            {"evidence_text": "", "contain_entities": []}
        ]

        # check if there is an answer in training
        entity_labels_sum = torch.sum(entity_labels)
        if train and not entity_labels_sum:
            raise ContinueWithNext("Answer pruned via max_entities restriction")

        # normalize adjacency matrix
        vec = torch.sum(ent_to_ev.to_dense(), dim=0)
        vec[vec == 0] = 1
        ent_to_ev = ent_to_ev.to_dense() / vec

        vec = torch.sum(ev_to_ent.to_dense(), dim=0)
        vec[vec == 0] = 1
        ev_to_ent = ev_to_ent.to_dense() / vec

        instance = {
            "question_id": idx,
            "on_medicine": turn["people"]["on_medicine"],
            "entities": entities_list,
            "entity_mask": entity_mask,
            "evidences": evidences_list,
            "evidence_mask": evidence_mask,
            "ent_to_ev": ent_to_ev,
            "ev_to_ent": ev_to_ent,
            "entity_labels": entity_labels,
            "evidence_labels": evidence_labels,
            "id_to_entity": id_to_entity,
            "id_to_evidence": id_to_evidence,
            "tsf": tsf,
            "question": question,
            "gold_answers": gold_answers,
        }
        return instance
