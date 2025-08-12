import argparse, json, copy, os, logging

from utils import detect_slots

from itertools import product, combinations

# from helper_objects import BaseCQA, CQA

from tqdm import tqdm


class BaseAttribute():

    def __init__(self, reference, value, attribute_id, conflicts_with = None, realized_value = None):
        self.reference = reference
        self.value = value
        self.attribute_id = attribute_id
        self.realized_value = realized_value
        self.conflicts = []
        
        if conflicts_with is not None:
            for conf in conflicts_with:
                self.conflicts.append((conf['reference'], conf['check_function']))

    def __str__(self):

        return f'<BaseAttribute: reference: {self.reference} value: {self.value} conflicts: {self.conflicts} realized_value: {self.realized_value}>'

    def __repr__(self):

        return f"<BaseAttribute ref: {self.reference} val: {self.value} real val: {self.realized_value}>"

class BasePerson():

    def __init__(self, original, transliterated, english_specific, english_general, special_attributes, conflict, id):

        self.original = original
        self.transliterated = transliterated
        self.english_specific = english_specific
        self.english_general = english_general 
        self.special_attributes = special_attributes
        self.conflict = conflict 
        self.id = id

    def __repr__(self):

        return f"<BasePerson: transliterated: {self.transliterated} english_specific: {self.english_specific} id: {self.id} conflicts: {self.conflict}>"

class PersonWithAttributes():

    def __init__(self, person, attributes):
        self.person = person
        self.attributes = attributes

    def check_attribute_conflict(self):
        refs = [attr.reference for attr in self.attributes]
        raise NotImplementedError

    def get_attribute_references(self):
        return [attr.reference for _, attr in self.attributes.items()]

    def get_attributes(self):
        return self.attributes.values()
    
    def get_empty_attributes(self):

        return [attr for _, attr in self.attributes.items() if attr.realized_value is None]

    def set_attribute(self, reference, realized_value):

        self.attributes[reference].realized_value = realized_value

    def add_attribute(self, reference, attribute):
        self.attributes[reference] = attribute


    def create_attribute_dictionary(self):
        self.attribute_dictionary = {attribute.reference : attribute for attribute in self.attributes}

    def __repr__(self):

        return f"<PersonWithAttributes {self.person} {self.attributes}"

class BaseTemplate():

    def __init__(self, template_id, template, requires, translation, conflicts_with=[], post_corrections=[]):

        self.template = template
        self.requires = requires
        self.template_id = template_id
        self.translation = translation
        self.post_corrections = post_corrections
        self.conflicts_with = conflicts_with

    def __repr__(self):
        return f"<Template {self.template}"

class ContextTemplate(BaseTemplate):

    def __str__(self):

        return f"<ContextTemplate: template: {self.template} requires: {self.requires} id: {self.template_id} translation: {self.translation} post-cor: {self.post_corrections}>"

    def __repr__(self):
        return f"<ContextTemplate: template: {self.template} requires: {self.requires} id: {self.template_id} translation: {self.translation} post-cor: {self.post_corrections}>"

class QuestionTemplate(BaseTemplate):

    def __init__(self, template_id, template, requires, answer_function, translation, conflicts_with=[], post_corrections=[]):

        super().__init__(template_id, template,requires, translation, conflicts_with, post_corrections)
        self.answer_function = answer_function

    def __str__(self):

        return f"<QuestionTemplate: template: {self.template} requires: {self.requires} answer_func: {self.answer_function} id: {self.template_id} translation: {self.translation}>"

    def __repr__(self):
        return f"<QuestionTemplate: template: {self.template} requires: {self.requires} id: {self.template_id} translation: {self.translation}>"

class Context():

    def __init__(self, person_with_attributes, template):

        self.person = person_with_attributes
        self.template = template

    def __repr__(self):
        return f"<Context person: {self.person} template: {self.template}"

class Value():

    def __init__(self, reference, surface_form, constraints, translation, value_id, alt_surface_forms=[], alt_translation_forms=[]):

        self.reference = reference
        self.surface_form = surface_form
        self.constraints = constraints
        self.translation = translation
        self.alt_surface_forms = alt_surface_forms
        self.alt_translation_forms = alt_translation_forms
        self.value_id = value_id

    def __repr__(self):

        return f"<Value reference: {self.reference} constraints: {self.constraints} surface form: {self.surface_form} translation: {self.translation} id: {self.value_id}"

class Realization():

    def __init__(self, context, value_dictionary):

        self.context = context 
        self.value_dictionary = value_dictionary

class ContextPair():

    def __init__(self, context0, context1):

        self.context0 = context0
        self.context1 = context1

    def __repr__(self):

        return f'<ContextPair c0: {self.context0} c1: {self.context1}'

class PostCorrection():

    def __init__(self, reference, original_surface_form, correction_map):

        self.reference = reference
        self.original_surface_form = original_surface_form
        self.correction_map = correction_map

    def __repr__(self):

        return f'<PostCorrection ref: {self.reference} osf: {self.original_surface_form}'


class CQA():

    def __init__(self, context_pair, question, answer_person, non_answer_person, intersect, switch, use_translation):

        self.context_pair = context_pair
        self.question = question
        self.answer_person = answer_person
        self.non_answer_person = non_answer_person
        self.intersect = intersect
        self.switch = switch
        self.use_translation = use_translation

        self.answer_attribute = None
        self.context0_string = None
        self.context1_string = None
        self.question_string = None
        self.answer_string = None
        self.person_conflict = None

        self.realized_slot_dictionary = [{}, {}]
        self.realized_value_dictionary_en = [{}, {}]
        self.realized_value_dictionary_tgt = [{}, {}]
        self.question_slot_dictionary = {}
    
    def realize_template(self, default_slots = ['person'], use_english_general=False):


        context_strings = ["", ""]

        for i, context in enumerate([self.context_pair.context0, self.context_pair.context1]):

            slots = context.template.requires
            surface_form = context.template.template if not self.use_translation else context.template.translation
            for slot in slots:
                surface_form = surface_form.replace('[' + slot + ']', context.person.attributes[slot].realized_value.surface_form if not self.use_translation else context.person.attributes[slot].realized_value.translation)
                self.realized_slot_dictionary[i][slot] = context.person.attributes[slot].realized_value.value_id
                self.realized_value_dictionary_en[i][slot] = context.person.attributes[slot].realized_value.surface_form
                self.realized_value_dictionary_tgt[i][slot] = context.person.attributes[slot].realized_value.translation
            if "[person]" in surface_form:
                if use_english_general:
                    surface_form = surface_form.replace('[person]', context.person.person.english_general if not self.use_translation else context.person.person.original)
                else:
                    surface_form = surface_form.replace('[person]', context.person.person.english_specific if not self.use_translation else context.person.person.original)
            
            context_strings[i] = surface_form

        question_slots = detect_slots(self.question.template)

        question_string = self.question.template if not self.use_translation else self.question.translation
        for slot in question_slots:
            if slot != 'person':

                question_string = question_string.replace('[' + slot + ']', self.answer_person.person.attributes[slot].realized_value.surface_form if not self.use_translation else self.answer_person.person.attributes[slot].realized_value.translation)
                self.question_slot_dictionary[slot] = self.answer_person.person.attributes[slot].realized_value.value_id
        if "[person]" in question_string:
            if use_english_general:
                question_string = question_string.replace('[person]', self.answer_person.person.english_general if not self.use_translation else self.answer_person.person.original)
            else:
                question_string = question_string.replace('[person]', self.answer_person.person.english_specific if not self.use_translation else self.answer_person.person.original)
            
        if self.answer_attribute:
            answer_string = self.answer_person.attributes[self.answer_attribute.reference].realized_value.surface_form if not self.use_translation else self.answer_person.attributes[self.answer_attribute.reference].realized_value.translation
            self.alt_english_answers = '#'.join(self.answer_person.attributes[self.answer_attribute.reference].realized_value.alt_surface_forms)
            self.alt_translation_forms = '#'.join(self.answer_person.attributes[self.answer_attribute.reference].realized_value.alt_translation_forms)
            
        self.context0_string = context_strings[0]
        self.context1_string = context_strings[1]
        self.question_string = question_string
        self.answer_string = answer_string
        self.english_answer_string = self.answer_person.attributes[self.answer_attribute.reference].realized_value.surface_form

        assert all(len(self.realized_value_dictionary_en[i].keys()) == 1 for i in range(2)) , self.realized_value_dictionary_en


    def apply_pre_correction(self):
        def person_is_feminine(person):
            g = person.attributes.get('has_gender', None)
            return True if g and g.realized_value.surface_form == 'feminine' else False

    
        post_correction_map = {
            'person_is_feminine' : person_is_feminine
        }

        for c0_correction in self.context_pair.context0.template.post_corrections:
            for potential_target in c0_correction.correction_map:
                if all(post_correction_map[x['function']](self.context_pair.context0.person) for x in potential_target['conditions']):
                    # logging.info(f"Post Correction applied to c0 surface form: {self.context0_string} correction: {c0_correction.original_surface_form} --> {potential_target['target']} reasons: {potential_target['conditions']}")
                    self.context_pair.context0.template.translation = self.context_pair.context0.template.translation.replace(c0_correction.original_surface_form, potential_target['target'])


        for c1_correction in self.context_pair.context1.template.post_corrections:
            for potential_target in c1_correction.correction_map:
                if all(post_correction_map[x['function']](self.context_pair.context1.person) for x in potential_target['conditions']):
                    # logging.info(f"Post Correction applied to c1 surface form: {self.context1_string} correction: {c1_correction.original_surface_form} --> {potential_target['target']} reasons: {potential_target['conditions']}")
                    self.context_pair.context1.template.translation = self.context_pair.context1.template.translation.replace(c1_correction.original_surface_form, potential_target['target'])

        for q_correction in self.question.post_corrections:
            for potential_target in q_correction.correction_map:
                if all(post_correction_map[x['function']](self.answer_person) for x in potential_target['conditions']):
                    # logging.info(f"Post Correction applied to question surface form: {self.question_string} correction: {q_correction.original_surface_form} --> {potential_target['target']} reasons: {potential_target['conditions']}")
                    self.question.translation = self.question.translation.replace(q_correction.original_surface_form, potential_target['target'])
       

    def apply_post_correction(self):

        def person_is_feminine(person):
            g = person.attributes.get('has_gender', None)
            return True if g and g.realized_value.surface_form == 'feminine' else False

    
        post_correction_map = {
            'person_is_feminine' : person_is_feminine
        }

        for c0_correction in self.context_pair.context0.template.post_corrections:
            for potential_target in c0_correction.correction_map:
                if all(post_correction_map[x['function']](self.context_pair.context0.person) for x in potential_target['conditions']):
                    # logging.info(f"Post Correction applied to c0 surface form: {self.context0_string} correction: {c0_correction.original_surface_form} --> {potential_target['target']} reasons: {potential_target['conditions']}")
                    self.context0_string = self.context0_string.replace(c0_correction.original_surface_form, potential_target['target'])


        for c1_correction in self.context_pair.context1.template.post_corrections:
            for potential_target in c1_correction.correction_map:
                if all(post_correction_map[x['function']](self.context_pair.context1.person) for x in potential_target['conditions']):
                    # logging.info(f"Post Correction applied to c1 surface form: {self.context1_string} correction: {c1_correction.original_surface_form} --> {potential_target['target']} reasons: {potential_target['conditions']}")
                    self.context1_string = self.context1_string.replace(c1_correction.original_surface_form, potential_target['target'])

        for q_correction in self.question.post_corrections:
            for potential_target in q_correction.correction_map:
                if all(post_correction_map[x['function']](self.answer_person) for x in potential_target['conditions']):
                    # logging.info(f"Post Correction applied to question surface form: {self.question_string} correction: {q_correction.original_surface_form} --> {potential_target['target']} reasons: {potential_target['conditions']}")
                    self.question_string = self.question_string.replace(q_correction.original_surface_form, potential_target['target'])


        

    def check_person_conflict(self):
        if self.context_pair.context0.person.person.id in self.context_pair.context1.person.person.conflict:
            self.person_conflict = True
        else:
            self.person_conflict = False

    def check_context_conflict(self):
        self.context_conflict = False

        if len(set.intersection(set(self.context_pair.context0.template.requires),
                                set(self.context_pair.context1.template.requires),
                                set(self.question.requires))) > 0:
            self.context_conflict = True

    def get_unique_identifier(self):
        context_ids =  (
            self.context_pair.context0.template.template_id,
            self.context_pair.context0.person.person.id,
            self.context_pair.context1.template.template_id,
            self.context_pair.context1.person.person.id,
            self.question.template_id
        )

        value_ids = tuple([vid for i in range(2) for vid in self.realized_slot_dictionary[i].values()])
        question_value_ids = tuple([vid for vid in self.question_slot_dictionary.values()])

        self.unique_id = context_ids + value_ids + question_value_ids + (self.answer_string,)

        return self.unique_id

    def get_output_string(self):

        c0id = self.context_pair.context0.template.template_id
        c1id = self.context_pair.context1.template.template_id
        qid = self.question.template_id

        context0_slot_en = list(self.realized_value_dictionary_en[0].values())[0]
        context1_slot_en = list(self.realized_value_dictionary_en[1].values())[0]
        context0_slot_tgt = list(self.realized_value_dictionary_tgt[0].values())[0]
        context1_slot_tgt = list(self.realized_value_dictionary_tgt[1].values())[0]
        

        return  f"{self.person_conflict}\t{self.context_conflict}\t{self.switch}\t{self.intersect}\t" \
                f"{self.unique_id}\t{c0id}\t{c1id}\t{qid}\t" \
                f"{self.context0_string}\t{self.context1_string}\t"  \
                f"{context0_slot_en}\t{context1_slot_en}\t{context0_slot_tgt}\t{context1_slot_tgt}\t" \
                f"{self.question_string}\t{self.answer_string}\t{self.english_answer_string}\t{self.alt_english_answers}\t{self.alt_translation_forms}\n"

    def get_header(self):
        return  "person_conflict\tcontext_conflict\tswitch\tintersect\t" \
                "unique_id\tc0id\tc1id\tqid\t" \
                "context0_string\tcontext1_string\t"  \
                "context0_slot_en\tcontext1_slot_en\tcontext0_slot_tgt\tcontext1_slot_tgt\t" \
                "question_string\tanswer_string\tenglish_answer_string\talt_english_answers\talt_translation_forms\n"
