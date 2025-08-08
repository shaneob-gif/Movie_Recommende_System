// Admin.java admin role has access to public and private info
package accessControl;


public class Admin extends roleBasedAccess {
    public void showAccess(){
        System.out.println("Admin Access");
        System.out.println(publicInfo);
        System.out.println(protectedInfo);
        System.out.println(defaultInfo);
        System.out.println(getPrivateInfo());
}
}

public class 

