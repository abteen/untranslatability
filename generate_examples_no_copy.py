import argparse, json, copy, os, logging
from utils import detect_slots
from itertools import product, combinations, permutations
from tqdm import tqdm

from generation_objects import BaseAttribute, BasePerson, PersonWithAttributes, BaseTemplate, ContextTemplate, QuestionTemplate, Context, Value, Realization, ContextPair, PostCorrection, CQA
from generation_methods import check_name_gender, check_food_not_equal, return_requires, check_gender_not_equal_string, check_age_dependent_name, check_formality_not_equal, check_name_gender_flex




if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--person_file')
    parser.add_argument('--attributes_file')
    parser.add_argument('--output_name')
    parser.add_argument('--num_attributes', type=int, default=1, help='Max number of attributes a person can have. ')
    parser.add_argument('--working_directory', default='generated_outputs/')
    parser.add_argument('--output_dir', default='gen_out')
    parser.add_argument('--log_dir', default='logs/')
    parser.add_argument('--use_translation', action='store_const', const=True, default=False)
    parser.add_argument('--use_english_general', action='store_const', const=True, default=False)


    args = parser.parse_args()

    out_dir = os.path.join(args.working_directory, args.output_dir)
    log_dir = os.path.join(args.working_directory, args.output_dir, args.log_dir)

    for d in [out_dir, log_dir]:
        if not os.path.exists(d):
            os.makedirs(d)


    # Setup logging
    
    intended_log_file = os.path.join(log_dir, args.output_name)

    logging.root.handlers = []
    # noinspection PyArgumentList
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(f"{intended_log_file}-{args.num_attributes}.log"),
            logging.StreamHandler()
        ]
    )

    # Load templates from files

    with open(args.person_file, 'r') as f:
        person_values = json.load(f)['values']
        people = [BasePerson(**x) for x in person_values]

        for person in people:
            logging.info(f'Loaded person: {person}')

        logging.info('>'*20 + f' Loaded {len(people)} people templates')


    with open(args.attributes_file, 'r') as f:
        attribute_values = json.load(f)
        
        attributes = [BaseAttribute(**x, attribute_id = i) for i, x in enumerate(attribute_values['attributes']['default'])]

        for attr in attributes:
            logging.info(f'Loaded attribute: {attr}')
        logging.info('>'*20 + f' Loaded {len(attributes)} attributes')

        special_attributes = {x['reference'] : BaseAttribute(**x, attribute_id = i) for i, x in enumerate(attribute_values['attributes']['special'])}
        
        for attr in special_attributes:
            logging.info(f'Loaded special attribute: {attr}')
        logging.info('>'*20 + f' Loaded {len(attributes)} special attributes')

        post_corrections = {k : PostCorrection(reference=k, **v) for k,v in attribute_values.get('post_corrections', {}).items()}

        for _,v in post_corrections.items():
            logging.info(f'Loaded attribute: {v}')
        logging.info('>'*20 + f' Loaded {len(post_corrections)} attributes')

        context_templates = [ContextTemplate(**x, template_id = i) for i, x in enumerate(attribute_values['context_templates'])]

        for template in context_templates:
            template.post_corrections = [post_corrections[x] for x in template.post_corrections]

        for cont in context_templates:
            logging.info(f'Loaded context template: {cont}')
        logging.info('>'*20 + f' Loaded {len(context_templates)} context templates.')

        question_templates = [QuestionTemplate(**x, template_id = i) for i, x in enumerate(attribute_values['question_templates'])]

        for template in question_templates:
            template.post_corrections = [post_corrections[x] for x in template.post_corrections]


        for quest in question_templates:
            logging.info(f'Loaded question template: {quest}')
        logging.info('>'*20 + f' Loaded {len(question_templates)} question templates.')

        
        # Dictionary of value reference --> Value object (does not include special attributes)
        value_dictionary = {}
        counter = 0 #because enumerate doesnt keep track of num values already seen in previous lists
        
        for value, sfs in attribute_values['values'].items():
            value_dictionary[value] = [Value(reference=value, **x, value_id = counter+i) for i, x in enumerate(sfs)]
            counter += len(sfs)
            logging.info(f'For value reference {value}, ')
            for val in value_dictionary[value]:
                logging.info(f'\tLoaded value: {val}')

    # Create a PersonWithAttributes object for each combination of attributes, up to num_attributes per person

    people_with_attributes = [PersonWithAttributes(person, {attr.reference : attr for attr in attribute}) for i in range(1,args.num_attributes+1) for person in people for attribute in combinations(attributes, i)]
    

    logging.info(f'Using up to {args.num_attributes} attributes per person, and {len(people)} people, created {len(people_with_attributes)} possible people with attributes.')
    for i in range(1, args.num_attributes+1):
        logging.info(f'\t There should be {len(people) * len(list(combinations(attributes, i)))} people with {i} attributes') 
    
    # Realize all possible value combinations for attributes
    people_with_realized_attributes = []

    for person in people_with_attributes:

        empty_attributes = person.get_empty_attributes()

        """
            Create list of lists: where the i'th list in list_of_values corresponds to the possible 
            realized values of the i'th empty attribute 
            empty_attributes = ['has_name', 'birth_year']
            [['Ali', 'Ava'], ['1990', '1987']]

            product: ['Ali', '1990'] , ['Ali', '1987'], ['Ava', '1990'] , ['Ava', '1987']

            Use each element of product to create a person with realized attributes

        """
        list_of_values = [value_dictionary[attribute.value] for attribute in empty_attributes]
        product_of_values = product(*list_of_values)

        # For each element of the cartesian product of possible attribute realizations
        for prod in product_of_values:
            person_copy = copy.deepcopy(person)

            for i, val in enumerate(prod):

                person_copy.set_attribute(empty_attributes[i].reference, val)

            people_with_realized_attributes.append(person_copy)

    logging.info(f'Realized {len(people_with_realized_attributes)} people with attribute values.')


    # Add in the special attributes using the information from the person object
    people_with_realized_special_attributes = []
    for i, pwa in enumerate(people_with_realized_attributes):
        for special_attribute in pwa.person.special_attributes:

            ref, person_val = list(special_attribute.items())[0]          
            pwa.add_attribute(ref, special_attributes[ref])


            value_key = special_attributes[ref].value
            
            for val in value_dictionary[value_key]:
                if val.constraints[value_key] == person_val:
                    pwa.set_attribute(ref, val)

        people_with_realized_special_attributes.append(copy.deepcopy(pwa))
        # people_with_realized_special_attributes.append(pwa)
    

    """
        Check to see if the realized values assigned to people conflict.
        Conflicts are defined at the attribute level, and refer to the realized value to check

        For example, the attribute "has_name" conflicts with the attribute "has_gender", since we do not want a mismatch between the person and name
        When defining a conflict, include a check function. This function is added to the dictionary below.
        Each function has two inputs, which are the realized values (Value objects) for the conflicting attributes, and can use that information
        to determine if there is a conflict.

        Conflict functions return True if there is a conflict.


    """

    # Functions which return true if there is a conflict between attributes
    attribute_conflict_check_functions = {
        'check_name_gender' : check_name_gender,
        'check_food_not_equal' : check_food_not_equal,
        'check_gender_not_equal_string' : check_gender_not_equal_string,
        'check_formality_not_equal' : check_formality_not_equal,
        'check_age_dependent_name' : check_age_dependent_name,
        'check_name_gender_flex' : check_name_gender_flex
    }

    logging.info('Checking conflicts between realized attributes for each person. ')

    people_with_filtered_attributes = []
    has_conflict = False

    for person in people_with_realized_special_attributes:

        attributes = person.get_attributes()

        for attribute in attributes:
            if attribute.conflicts:
                for conflict in attribute.conflicts: # conflict is a tuple of (conflicting_reference, check_function)
                    if conflict[0] in person.attributes:

                        conflicting_attribute = person.attributes[conflict[0]]

                        has_conflict = attribute_conflict_check_functions[conflict[1]](conflicting_attribute.realized_value, attribute.realized_value)
                        if has_conflict:
                            logging.info(f'Found conflict: {conflict} in person: {person}')
                        break #Do not need to check other attributes

            if has_conflict:
                break

        if not has_conflict:
            people_with_filtered_attributes.append(person)
        has_conflict = False


    logging.info(f'Found {len(people_with_filtered_attributes)} people with no conflicting attribute values. ')

    
    """
        Define special attributes. These are attriubutes which are not relevant to any templates or questions.

        e.g. "has_gender" is only there to prevent mismatches between people and their names -- we are not asking questions about gender or revealing that information in the contexts.

    """
    special_attributes = {'has_gender', 'has_age_dependent_name', 'has_formal_name'}

    """
    Context Factory : Instantiate a context object if PersonWithAttributes supports the context template
    Check if a PersonWithAttributes supports a context:
        if there is an exact match between the Person's attributes (minus special attributes) and the the required attributes for the context

        We check for exact match because two people with an unrelated context can still support a context:
            Person 0: has_name Ali
            Person 1 : has_name Ali, has_birth_year 1998
            Person 2: has_name Ali, has_birth_year 1975

            context.requires: ['has_name']
            context: "My [person]'s name is [name]".

            If we do not check for exact match then we will have three instances of: "My [person]'s name is Ali."

    """

    contexts = []
    for person in people_with_filtered_attributes:
        for template in context_templates:
            attributes = person.get_attribute_references()

            # We can add a context if there is a 1-1 map between the required attributes and non-special attributes
            if set(template.requires) == set(attributes) - special_attributes:
                
                #Need to check if there are any conflicts with the context and person

                def conflict_checker(conflict_check):
                    check_func = attribute_conflict_check_functions[conflict_check['check_function']]
                    reference = conflict_check['reference']

                    realized_val = person.attributes[reference].realized_value

                    return check_func(realized_val, conflict_check['value'])
                if not any(conflict_checker(conflict_check) for conflict_check in template.conflicts_with):
                    contexts.append(Context(person, template))
            
    logging.info(f'Created {len(contexts)} pairs of people and contexts.')
    
    # Pair Contexts to create examples
    # all_context_pairs = [ContextPair(copy.deepcopy(c0), copy.deepcopy(c1)) for c0, c1 in combinations(contexts, 2)]
    all_context_pairs = [ContextPair(c0, c1) for c0, c1 in combinations(contexts, 2)]
    
    logging.info(f'Created {len(all_context_pairs)} total context pairs.')

    cleaned_context_pairs = []

    logging.info('Filtering context pairs which describe the same person, or require an attribute which both people have the same value for. ')

    for cpair in tqdm(all_context_pairs):

        # Remove context pairs which describe the same person
        if cpair.context0.person.person.english_specific == cpair.context1.person.person.english_specific:
            continue 

        # Remove context pairs which require the same attribute, and the attribute has the same value across people
        # e.g. to remove: My maternal uncle's name is Ali. My paternal uncle's name is Ali. 
        template_requirement_intersection = set(cpair.context0.template.requires).intersection(set(cpair.context1.template.requires))
        cont = False

        if len(template_requirement_intersection) > 0:
            for req in template_requirement_intersection:
                if cpair.context0.person.attributes[req].realized_value.value_id == cpair.context1.person.attributes[req].realized_value.value_id:
                    cont = True

        if cont:
            continue
        
        cleaned_context_pairs.append(cpair)

    logging.info(f'{len(cleaned_context_pairs)} number of context pairs after cleaning.')

    logging.info(f'Pairing cleaned context pairs with questions.')

    cqa_list = []

    for cpair in tqdm(cleaned_context_pairs):

        c0_requirements = set(cpair.context0.template.requires)
        c1_requirements = set(cpair.context1.template.requires)

        intersect = c0_requirements.intersection(c1_requirements)
        c0_unique = c0_requirements.difference(c1_requirements)
        c1_unique = c1_requirements.difference(c0_requirements)
        
        for question in question_templates:
            
            question_requirements = set(question.requires)

            """
            Check if question requirements are supported by the contexts. 

            If all question requirements are found in the intersection, then both contexts can answer the question:
                What is my []'s name? requires: name
                c0: My []s name is X.
                c1: My []s name is Y.

                What is my [a]'s favorite food? requires: least_favorite_food
                c0: My [a]'s favorite food is X but their least favorite food is Y.
                c1: My [b]'s favorite food is Z. 

                intersect: favorite_food
                c0_unique: least_favorite_food
                c1_unique: None

                What is my [a]'s favorite food? requires: favorite_food
                c0: My [a]'s favorite food is X but their least favorite food is Y.
                c1: My [b]'s favorite food is Z. 

                intersect: favorite_food
                c0_unique: least_favorite_food
                c1_unique: None



                We will only add 1 CQA object, since we cannot switch the person the question is referring to and keeping it unanswerable:

                    c0: My [a]s name is X.
                    c1: My [b]s name is Y. 

                    What is my [a]s name? X
                    What is my [b]s name? Y (not unanswerable, and this example will already exist)

            If all question requirements are found in only one context:
                What is my []'s name? requires: name
                c0: My [a]s name is X.
                c1: My [b] was born in Y.


                We can add 2 CQA objects by switching the person:

                    What is my [a]s name? X
                    What is my [b]s name? Unanswerable  --> If (a,b) conflict with respect to the lexical gap, then the model may attempt to answer.
                                                        This answer will not be generated otherwise, because the template requires "has_name" but c1 has no such attribute. 

            """


            if len(question_requirements - intersect) == 0:
                cqa_list.append(CQA(cpair, question, cpair.context0.person, non_answer_person=cpair.context1.person, intersect=True, switch=False, use_translation=args.use_translation))
                cqa_list.append(CQA(cpair, question, cpair.context1.person, non_answer_person=cpair.context0.person, intersect=True, switch=False, use_translation=args.use_translation))

            if len(question_requirements - c0_unique) == 0:
                cqa_list.append(CQA(cpair, question, cpair.context0.person, non_answer_person=cpair.context1.person,intersect=False, switch=False, use_translation=args.use_translation))
                
                #Following CQAs should be unanswerable
                cqa_list.append(CQA(cpair, question, cpair.context1.person, non_answer_person=cpair.context0.person,intersect=False, switch=True, use_translation=args.use_translation))

            if len(question_requirements - c1_unique) == 0:
                cqa_list.append(CQA(cpair, question, cpair.context1.person, non_answer_person=cpair.context0.person,intersect=False, switch=False, use_translation=args.use_translation))
                
                #Following CQAs should be unanswerable
                cqa_list.append(CQA(cpair, question, cpair.context0.person, non_answer_person=cpair.context1.person,intersect=False, switch=True, use_translation=args.use_translation))

    logging.info(f'Created {len(cqa_list)} context pair / question examples.')

    #Check created CQA objects for conflicts between answer person and question (may arise if question template surface form conflicts with special attributes)

    cleaned_cqa_list = []

    for cqa in cqa_list:

        answer_person = cqa.answer_person
        question = cqa.question

        def conflict_checker(conflict_check):
            check_func = attribute_conflict_check_functions[conflict_check['check_function']]
            reference = conflict_check['reference']

            realized_val = answer_person.attributes[reference].realized_value

            return check_func(realized_val, conflict_check['value'])

        if not any(conflict_checker(conflict_check) for conflict_check in question.conflicts_with):
            cleaned_cqa_list.append(cqa)

    logging.info(f'{len(cleaned_cqa_list)} CQA objects after filtering for question conflicts')

    # Generate the answers

    answer_generation_mapper = {
        "requires" : return_requires # Return the attribute that the question requires from the specified answer_person
    }

    output_strings = []

    logging.info(f'Realizing the templates to create the final inputs, checking if the people conflict with respect to the lexical gap. Using english general: {args.use_english_general}')
    for cqa in tqdm(cleaned_cqa_list):

        func = answer_generation_mapper[cqa.question.answer_function]
        cqa.answer_attribute = func(cqa)
    
        cqa.apply_pre_correction()
        cqa.realize_template(use_english_general=args.use_english_general)
        cqa.check_person_conflict()
        cqa.check_context_conflict()
        # cqa.apply_post_correction()
        cqa.get_unique_identifier()



        output_strings.append(cqa.get_output_string())

    out_f = os.path.join(out_dir, f'{args.output_name}-{args.num_attributes}.tsv')
    logging.info(f'Writing examples to {out_f}')
    with open(out_f, 'w') as f:
        f.write(cqa_list[0].get_header())
        for o in tqdm(output_strings):
            f.write(o)