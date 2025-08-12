from generation_objects import BaseAttribute, Value

def check_name_gender(val1, val2):
    if val1.constraints['gender'] != val2.constraints['gender']:
        return True
    return False

def check_name_gender_flex(val1, val2):
    v1 = val1.constraints.get('gender', None)
    v2 = val2.constraints.get('gender', None)

    if v1 is not None and v2 is not None and v1 != v2:
        return True
    return False

def check_gender_not_equal_string(val, gender_string):
    if val.constraints['gender'] != gender_string:
        return True
    return False

def check_formality_not_equal(val, formality_string):
    if val.constraints['formal_name'] != formality_string:
        return True
    return False

def check_food_not_equal(val1, val2):
    if val1.surface_form == val2.surface_form:
        return True
    return False

def check_age_dependent_name(val1, val2):
    if val2.reference == 'year':
        return True
    return False

def return_requires(cqa):

    if len(cqa.question.requires) > 1:
        print('Cannnot use \'requires\' answer function when question has more than one required attribute.')
        raise AssertionError

    potential_answer_attribute = cqa.answer_person.attributes.get(cqa.question.requires[0], None)

    if potential_answer_attribute is None and cqa.switch:

        potential_answer_attribute = BaseAttribute("unanswerable", "unanswerable", -1, None, Value("unanswerable", "unanswerable", None, "unanswerable", -2))
        cqa.answer_person.add_attribute("unanswerable", potential_answer_attribute)

    return potential_answer_attribute